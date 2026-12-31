from kernel import *
from allocations import fullgroups,slots
import experiment as xp
def signs():
 b=np.random.default_rng(90731).choice([-1.,1.],size=(32,64)).astype('f')
 b[0]=1;b[:,0]=1
 return t.from_numpy(b)
def ranges(g):return [fs0[g],round(.75*fs0[g],1),round(1.25*fs0[g],1)]
H7=fullgroups['h7']
def fit():
 load();begin=time.time();ms=signs()[:,None,:]
 costs=np.zeros((48,32,3));cnt=0
 for _,name,seq in windows():
  if int(name[-2:])%8 not in ([4,5,6,7] if name.startswith('1342') else [0,1,2,3]):continue
  if not (C/(name+'.pt')).exists():prep(name,seq)
  ids,K,V=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(seq,ids)
  x=batch(seq);cnt+=1
  for j in range(24):
   xp.M=M
   q,k,v,su,sv=inputs(x,j,K[j],V[j])
   d=dense(q,k,v,su,sv)
   for h in range(2):
    g=2*j+h
    if g in H7:continue
    ix=slots('h7',g)
    qa,sq=quant(q[h,::8]);kb,sk=quant(k[h])
    xp.M=len(qa)
    tail=su[h,::8]
    edge=q[h,::8]@k[h,ix].T/8
    for start in range(0,32,8):
     s=ms[start:start+8]
     u,pk=planes(qa*s,kb*s)
     for r,f in enumerate(ranges(g)):
      z=code(u,t.full((len(s),),f,dtype=t.double))
      logits=z*(sq[:,None]*sk[None,:]*(f/120))
      logits[:,:,ix]=edge
      y=att(logits,v[h],tail.expand(len(s),-1,-1),sv[h])
      costs[g,start:start+8,r]+=(y-d[h,::8]).square().mean((1,2)).numpy()
   x=finish(x,d.view(1,14,L,64),j)
  print(name,time.time()-begin,flush=True)
 assert cnt==8
 save('loss',[dict(group=g,mask=m,range_id=r,loss=costs[g,m,r]/cnt)for g in range(48) if g not in H7 for m in range(32)for r in range(3)])
 choices={}
 for g in range(48):
  if g in H7:continue
  z=costs[g];a,r=map(int,np.unravel_index(z.argmin(),z.shape))
  choices[g]=dict(base=[0,0],random=[1,0],sign=[int(z[:,0].argmin()),0],scale=[0,int(z[0].argmin())],joint=[a,r],digital=[0,0])
 (R/'choices.json').write_text(json.dumps(choices,indent=1))
if __name__=='__main__':fit()
