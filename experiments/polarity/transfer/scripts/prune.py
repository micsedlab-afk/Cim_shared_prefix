"""Nonnegative-loss pruning of the uniform calibration grid. FP32 attention, FP64 reductions."""
from fit_endpoint import *
import time
from intervene import dump,B,R
configs=[(f,g) for f in FG for g in GG]
pivot=[configs.index((f,g)) for f in (156.,187.65,200.,224.) for g in (.98,1.02,1.06,1.10)]
class Search:
 def __init__(self,tup):
  g,u,mult,exact,ix,v,tail,sv,truth,d,peak=tup
  self.group=g
  assert u.shape==(8,4,14,2048)
  self.n=112
  self.ix=ix
  self.target=truth.reshape(self.n,64)
  self.val=t.cat((v,sv),1)
  self.mult=mult.reshape(self.n,2048)
  self.edge=exact.reshape(self.n,2048)[:,ix]
  self.tail=tail.reshape(self.n,16)
  self.scale=t.tensor([g*f/15 for f,g in configs])
  # Convert once per distinct full scale in either implementation.
  xp.M=14
  self.z=t.stack([code(u,t.full((8,),f,dtype=t.double))for f in FG],1).view(8,24,14,P).transpose(1,2).reshape(self.n,24,P)
  self.logical=0;self.executed=0
  self.bank=np.zeros((240,self.n),dtype=np.float64)
  self.visited=np.zeros_like(self.bank,dtype=bool)
 def calc(self,ii,jj):
  if not len(ii):return
  # Candidate dimension is padded to a multiple of 16. Count every padded row.
  count=len(ii);ids=t.tensor(ii,dtype=t.long)
  if count%16:ids=t.cat([ids,ids[:1].expand(16-count%16)])
  for k in range(0,len(jj),min(16,2048//len(ids))):
   rows=jj[k:k+min(16,2048//len(ids))]
   q=t.tensor(rows,dtype=t.long);b=len(rows)
   score=self.z[q[:,None],ids[None,:]//10]*(self.mult[q,None]*self.scale[None,ids,None])
   score[:,:,self.ix]=self.edge[q,None,:]
   prob=t.cat((score,self.tail[q,None,:].expand(-1,len(ids),-1)),2).softmax(-1)
   v=self.val[q//14]
   y=t.bmm(prob,v)
   cost=(y[:,:count]-self.target[q,None]).double().square().mean(2)
   self.bank[np.ix_(ii,rows)]=cost.numpy().T
   self.visited[np.ix_(ii,rows)]=True
   self.logical+=count*b;self.executed+=len(ids)*b
 def solve(self,mode):
  if mode=='full':self.calc(np.arange(240),np.arange(112))
  else:
   self.calc(pivot,np.arange(112))
   partial=self.bank.sum(1)
   best=min(pivot,key=lambda j:partial[j])
   bound=partial[best]
   order=np.argsort(-self.bank[best],kind='stable') if mode=='sorted' else np.arange(112)
   remaining=np.setdiff1d(np.arange(240),pivot)
   k=0
   for stop in (2,6,14,30,54,82,112):
    self.calc(remaining,order[k:stop]);k=stop
    rem=self.bank[remaining].sum(1)
    remaining=remaining[rem<=bound]
  costs=self.bank.sum(1)/112;best=costs.argmin()
  assert self.visited[best].all()
  assert (costs[~self.visited.all(1)]>costs[best]).all()
  return dict(group=self.group,method=mode,winner=best,fs=configs[best][0],gain=configs[best][1],mse=costs[best],logical=self.logical,executed=self.executed,complete=int(self.visited.all(1).sum()))
def compare(tup,method):
 a=time.process_time();b=time.perf_counter()
 engine=Search(tup);row=engine.solve(method)
 row.update(cpu=time.process_time()-a,wall=time.perf_counter()-b)
 return engine,row
def benchmark():
 assert t.get_num_threads()==1 and len(configs)==240 and len(pivot)==16
 ref={(int(r['group']),float(r['fs']),float(r['gain'])):float(r['digital'])for r in read('search') if r['uniform']=='1'}
 methods=['full','natural','sorted']
 timings=[]; checks=[]; outputs=[]
 for i,tup in enumerate(cache(list(calibrate()),frozen())):
  g=tup[0];legacy=np.array([ref[g,*k]for k in configs]);dest=B/f'p{g}.npz'
  if not dest.exists():
   # Untimed pilot and full-width batches to warm allocations and kernels.
   warm=Search(tup);warm.calc(pivot,np.arange(14));warm.calc(np.arange(240),np.arange(4));del warm
   times=[];engines={}
   for rep in range(3):
    offset=(i+rep)%3
    for pos,key in enumerate(methods[offset:]+methods[:offset]):
     obj,r=compare(tup,key)
     times.append(dict(rep=rep,position=pos,**r))
     if key in engines:
      assert np.array_equal(obj.bank,engines[key].bank)
     engines[key]=obj
   full=engines['full'].bank
   for mode,obj in engines.items():
    delta=abs(obj.bank-full)[obj.visited].max()
    assert delta==0,(mode,g,delta)
   tmp=dest.with_suffix('.tmp.npz')
   np.savez(tmp,bank=full,sorted=engines['sorted'].visited,natural=engines['natural'].visited,times=json.dumps(times,default=lambda x:x.item()))
   tmp.replace(dest)
   del obj,engines
  with np.load(dest)as src:
   times=json.loads(str(src['times']));full=src['bank']
   assert np.isfinite(full).all()
   timings.extend(times)
   exact=full.mean(1)
   checks.append(dict(group=g,legacy_argmin=legacy.argmin(),argmin=exact.argmin(),max_mse_change=abs(exact-legacy).max(),min_gap=np.diff(np.sort(exact))[0],pilot=min(pivot,key=exact.__getitem__),visited_max_difference=0))
   for j,(fs,gain) in enumerate(configs):
    outputs.append(dict(g=g,id=j,full=exact[j],bound=(full[j]*src['sorted'][j]).mean(),count=src['sorted'][j].sum(),natural=src['natural'][j].sum()))
  print(g,legacy.argmin(),exact.argmin(),times[0]['executed'],round(sum(row['cpu']for row in times),1),flush=True)
 dump('timing',timings);dump('comparison',checks);dump('bounds',outputs)
if __name__=='__main__':benchmark()
