"""Static post-quantization sign selection. No model weights or prefix data leave the machine."""
import small as sm
from small import B,R,write,read
import fit_endpoint as fit, experiment as xp,model as qm,corpus,guarded
from fit_endpoint import H,t,np,slots,frozen,signs,quant,time,sys,Path,calibrate,H7,P,L
from safetensors import safe_open
def shape(tag):
 return (24,2,7,qm) if tag=='q' else (30,3,3,sm)
def blocks(tag,g):
 if tag=='q':return slots('h7',g)
 if g<13:return None
 n,extra=divmod(P*2,77)
 n+=int(g-13<extra)
 return list(range(4))+list(range(P-n+4,P))
def basis(tag):
 if tag=='q':return {g:signs()[int(v['mask'])]for g,v in frozen().items()}
 return {g:signs()[1] for g in range(13,90)}
def windows(tag,train):
 if tag=='s':return list(sm.items(train))
 return list(calibrate() if train else corpus.items())
def root(tag,train):
 if tag=='s':return B
 return qm.C if train else corpus.B
def load(tag):
 if tag=='s':sm.load();return
 if not qm.w:
  with safe_open(str(qm.D/'model.safetensors'),framework='pt')as f:
   for k in f.keys():qm.w[k.removeprefix('model.')]=f.get_tensor(k).float()
def inp(tag,x,j):
 layers,h,r,mod=shape(tag)
 q,k,v=mod.project(x,j,P)
 q=q.reshape(-1,r*L,64)
 su=(q.reshape(-1,r,L,64)@k.float().reshape(-1,1,L,64).transpose(-1,-2))/8
 su=su.masked_fill(t.ones(L,L,dtype=t.bool).triu(1),float('-inf')).reshape(-1,r*L,L)
 return q,su,v.float().reshape(-1,L,64)
def teacher(tag,train,probe=None):
 load(tag);layers,h,r,mod=shape(tag);pre=basis(tag)
 assert sum(P if blocks(tag,g)is None else len(blocks(tag,g))for g in range(layers*h))==layers*h*P//6
 seqs=windows(tag,train) if probe is None else list(probe)
 for start in range(0,len(seqs),8):
  batch=seqs[start:start+8];names=[n for n,_ in batch]
  ids=[];kk=[];vv=[]
  for n,s in batch:
   a,k,v=t.load((root(tag,train) if probe is None else B)/(n+'.pt'),weights_only=True);assert t.equal(s,a)
   ids.append(s[P:P+16]);kk.append(k);vv.append(v)
  x=mod.emb(t.stack(ids))
  for j in range(layers):
   q,su,sv=inp(tag,x,j);k=t.cat([z[j]for z in kk]).float();v=t.cat([z[j]for z in vv]).float()
   d=xp.dense(q,k,v,su,sv)
   for u in range(h):
    g=h*j+u;ix=blocks(tag,g)
    if ix is None:continue
    qh=q[u::h,::8];kh=k[u::h];vh=v[u::h]
    a,sq=quant((qh*pre[g])@H);b,sk=quant((kh*pre[g])@H)
    mult=sq[:,:,None]*sk[:,None,:]/8
    exact=(a@b.transpose(-1,-2))*mult
    exact[:,:,ix]=(qh@kh[:,ix].transpose(-1,-2))/8
    tail=su[u::h,::8];val=sv[u::h]
    truth=xp.att(exact,vh,tail,val)
    yield names,g,a,b,ix,mult,exact,tail,vh,val,truth,d[u::h,::8]
   x=mod.finish(x,d.view(len(batch),r*h,L,64),j)
def gram(a,b):
 def dot(x):return x.transpose(1,2)@x
 a=a.double();b=b.double()
 return ((dot(a)*dot(b.abs())+dot(a.abs())*dot(b))*.5).sum(0).numpy()
def solve(G,seed):
 # Joint deterministic multistart descent/ascent. Complementary solutions are equivalent.
 start=np.random.default_rng(seed).choice([-1.,1.],size=(32,64));start[0]=1
 def local(d):
  x=start.copy();m=G.copy()*d;np.fill_diagonal(m,0)
  for _ in range(2048):
   delta=-4*x*(x@m)
   j=delta.argmin(1);idx=np.flatnonzero(delta.min(1)<0)
   if not len(idx):break
   x[idx,j[idx]]*=-1
  assert np.min(-4*x*(x@m))>=0
  z=x[((x@G*x).sum(1)*d).argmin()]
  return z*z[0]
 return {'orig':start[0],'balance':local(1),'stress':local(-1),'random':start[1]*start[1,0]}
def signword(u):return ''.join('1' if i<0 else '0'for i in u)
def masks(tag):
 return {(int(i['group']),i['policy']):t.tensor([1. if x=='0' else -1. for x in i['mask']])for i in read(tag+'_mask')}
def fit_masks(tag):
 rr=[];start=time.time();grams={}
 for names,g,a,b,ix,*rest in teacher(tag,True):
  active=t.ones(P,dtype=t.bool);active[ix]=False
  G=gram(a,b[:,active]);grams[str(g)]=G
  count=len(names)*a.shape[1]*int(active.sum())
  for label,s in solve(G,93001+g).items():
   rr.append(dict(group=g,policy=label,mask=signword(s),train_risk=(s@G@s)/count,rows=count))
  if len(rr)%40==0:print(tag,g,round(time.time()-start,1),flush=True)
 write(tag+'_mask',rr)
 np.savez_compressed(B/(tag+'_gram.npz'),**grams)
 print('done',tag,len(rr),round(time.time()-start,1))
if __name__=='__main__':fit_masks(sys.argv[1])
