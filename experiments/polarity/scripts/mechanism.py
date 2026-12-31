"""Exploratory paired conversion diagnostic. One dense query step per test passage."""
from fit import *
from safetensors import safe_open
from itertools import product
import model
def run(names):
 # Preserve the same teacher state on every comparison. Dense prefill caches reused.
 ids=[];KK=[];VV=[]
 for name in names:
  while not (C/(name+'.pt')).exists():
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError(name)
   time.sleep(2)
  seq,ks,vs=t.load(C/(name+'.pt'),weights_only=True)
  ids.append(seq[P:P+1]);KK.append(ks);VV.append(vs)
 out=[];sel=json.load(open('results/choices.json'));ms=signs();xp.M=7
 with safe_open(str(D/'model.safetensors'),framework='pt') as f:
  x=t.stack([f.get_slice('model.embed_tokens.weight')[int(i):int(i)+1].float() for i in ids])
  for j in range(24):
   w.clear()
   for n in f.keys():
    if n.startswith('model.layers.'+str(j)+'.'):w[n.removeprefix('model.')]=f.get_tensor(n).float()
   qq,ky,vy=project(x,j,P)
   nxt=[]
   for ix,name in enumerate(names):
    K=KK[ix][j].float();V=VV[ix][j].float()
    q=qq[ix].reshape(2,7,64);su=q@ky[ix].float().transpose(1,2)/8;sv=vy[ix].float()
    dense_score=q@K.transpose(1,2)/8;d=att(dense_score,V,su,sv);nxt.append(d)
    for h in range(2):
     g=2*j+h
     if g in H7:continue
     labels=['base','sign','scale','joint']
     pairs=[sel[str(g)][k] for k in labels]
     m=ms[[z[0]for z in pairs],None]
     fs=t.tensor([ranges(g)[z[1]]for z in pairs],dtype=t.double)
     a,sq=quant(q[h]);b,sk=quant(K[h])
     u,pk=planes(a*m,b*m)
     z=code(u,fs)
     signed=a@b.T
     assert t.equal((a*m)@(b*m).transpose(1,2),signed.expand(4,-1,-1))
     # Exact integer partials before any plane nonlinearity.
     ideal=t.stack([(a*m*i).relu()@(b*m*k).relu().transpose(1,2)for i,k in product([1,-1],repeat=2)],1).contiguous()
     assert t.equal(ideal[:,0]-ideal[:,1]-ideal[:,2]+ideal[:,3],signed.expand(4,-1,-1))
     za=code(ideal,fs)
     unclipped=(ideal.double()*(15/fs)[:,None,None,None]+.5).floor().amax(1)<=15
     active=t.ones(P,dtype=t.bool);active[slots('h7',g)]=False
     gap=(z[1]-z[0]).abs()[:,active]
     gu=(za[1]-za[0]).abs()[:,active];ok=unclipped[0,:,active]&unclipped[1,:,active]
     assert gap.max()<=30 and (gu[ok]<=2).all()
     sc=z*(fs.float()/120)[:,None,None]*sq[None,:,None]*sk
     sc[:,:,~active]=dense_score[h][:,~active]
     truth=att(sc,V[h],su[h].expand(4,-1,-1),sv[h])
     mse=(truth-d[h]).square().mean((1,2))
     out.append(dict(window=name,group=g,total=gap.numel(),changed=int((gap>0).sum()),beyond2=int((gap>2).sum()),max_delta=int(gap.max()),ideal_unclipped=int(ok.sum()),ideal_max=int(gu[ok].max()) if ok.any() else 0,peak=pk,**dict(zip(labels,mse.tolist()))))
   x=finish(x,t.stack(nxt).reshape(len(ids),14,1,64),j)
   w.clear()
 return out
if __name__=='__main__':
 rr=[]
 for i in (2,6,10,14):
  names=[f'{b}_{j:02d}'for j in [i,i+2] for b in [1661,1228]]
  rr+=run(names);print(names,len(rr),flush=True)
  save('mechanism',rr)
