"""Aggregate by title, not score. Archive checks use archived sample-level NLL sums."""
import csv,math,numpy as np,itertools
from pathlib import Path
from collections import Counter
D=Path('joint/results')
def read(k):return list(csv.DictReader(open(D/(k+'.csv'))))
def save(k,data):
 with open(D/(k+'.csv'),'w',newline='')as f:
  c=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');c.writeheader();c.writerows(data)
def subset(r,**kv):return [x for x in r if all(x[k]==v for k,v in kv.items())]
def total(r,k):return sum(float(x[k])for x in r)
def mean(r,k):return total(r,k)/len(r)
def llama():
 a=read('llama_sample_arm');b=read('llama_reference')
 assert len(a)==96 and len(b)==12
 out=[]
 for p in [512,2048,16384]:
  local=subset(a,Lp=str(p));assert len(local)==32
  all_nll={}
  for k in ['R0','R1','R2','R3']:
   r=subset(local,arm=k);assert len(r)==8 and all(int(x['token_count'])==128 for x in r)
   assert len(set(x['sample_id']for x in r))==8
   r.sort(key=lambda x:x['sample_id'])
   all_nll[k]=np.array([float(x['nll_sum'])/128 for x in r])
   np.testing.assert_allclose(all_nll[k],[float(x['mean_nll']) for x in r],rtol=0,atol=1.e-12)
  for u,v in [('R1','R0'),('R2','R1'),('R3','R2'),('R3','R0'),('R3','R1')]:
   d=all_nll[u]-all_nll[v];delta=d.mean();ppl=math.expm1(delta)
   if (u,v)!=('R3','R1'):
    z,=subset(b,prefix_tokens=str(p),comparison=u+'-'+v)
    np.testing.assert_allclose([delta,ppl],[float(z[k])for k in ('delta_nll','relative_ppl')],rtol=0,atol=1.e-12)
   out.append(dict(prefix=p,contrast=u+'-'+v,delta_nll=delta,ppl_pct=100*ppl,positive=int(sum(d>0))))
 save('historical',out)
 print('Recovered',[(x['prefix'],round(x['ppl_pct'],4))for x in out if x['contrast']=='R3-R1'])
def analyze():
 books=[];contr=[];summary=[];bounds=[];stress=[];order=['base','fixed','retuned','pair','joint','random'];cols=['clip','mass','score','mse','kl','nll','agree','correct']
 draw=np.random.default_rng(4103).integers(0,8,(50000,8));pm=np.array(list(itertools.product([-1,1],repeat=8)))
 for tag,n in [('q',41),('s',77)]:
  local=read(tag+'_local');dec=read(tag+'_targets');diag=read(tag+'_diag');sweep=read(tag+'_offsets');bound=read(tag+'_bounds')
  assert len(local)==n*8*6==len(set((x['window'],x['group'],x['arm'])for x in local))
  assert len(dec)==8*16*8==len(set((x['window'],x['position'],x['arm'])for x in dec))
  assert len(diag)==56 and all(int(x['groups'])==n and int(x['coeff'])==int(x['clip'])==0 and int(x['peak_batch'])<=240 for x in diag)
  assert len(sweep)==8*2*16 and len(bound)==2*n*8
  names=sorted(set(x['window']for x in dec));assert len(names)==8
  keep=np.array(['1727_'not in x for x in names]);assert keep.sum()==7
  vals={}
  for arm in order+['dense','rdigital']:
   z=[]
   for w in names:
    r=subset(local,window=w,arm=arm);t=subset(dec,window=w,arm=arm);assert len(t)==16
    row=dict(model=tag,window=w,arm=arm,clip='',mass='',score='',mse='')
    if arm in order:
     assert len(r)==n;nn=total(r,'rows');row.update(clip=total(r,'clips')/nn,mass=mean(r,'mass'),score=total(r,'score')/nn,mse=mean(r,'mse'))
    row.update({k:mean(t,k)for k in cols[4:]});books.append(row);z.append(row)
   tmp=dict(model=tag,arm=arm,**{k:''for k in cols})
   for k in cols if arm in order else cols[4:]:
    vals[arm,k]=np.array([x[k]for x in z]);tmp[k]=float(vals[arm,k].mean())
   summary.append(tmp)
  for u,v in [(x,'base')for x in order[1:]]+[('joint','pair'),('joint','random'),('retuned','fixed')]:
   for k in cols:
    d=vals[u,k]-vals[v,k]
    lo,hi=np.percentile(d[draw].mean(1),[2.5,97.5])
    contr.append(dict(model=tag,arm=u,ref=v,metric=k,diff=d.mean(),lo=lo,hi=hi,lower=int(sum(d<0)),p=np.mean(abs(pm@d/8)>=abs(d.mean())-1e-15),omit1727=d[keep].mean(),loo_min=min((d.sum()-d)/7),loo_max=max((d.sum()-d)/7)))
  for arm in ['base','joint']:
   r=subset(bound,arm=arm);nn=int(total(r,'rows'))
   assert all(int(x['low'])<=int(x['diglow'])<=int(x['mid'])<=int(x['dighigh'])<=int(x['high'])<=int(x['rows'])for x in r)
   bounds.append(dict(model=tag,arm=arm,rows=nn,**{k:int(total(r,k)) for k in ['low','diglow','mid','dighigh','high']}))
   assert int(total(r,'mid'))<=total(subset(local,arm=arm),'clips')
   for j in range(16):
    code=format(j,'04b');t=subset(sweep,arm=arm,corner=code);assert len(t)==8 and nn==total(t,'rows')
    stress.append(dict(model=tag,arm=arm,corner=code,mse=mean(t,'mse'),clip=total(t,'clips')/nn))
  print(tag,Counter(x['kind']for x in read(tag+'_policy')if x['arm']=='joint'))
 save('book_means',books);save('effects',contr);save('summary',summary);save('limits',bounds);save('corners',stress)
if __name__=='__main__':llama();analyze()
