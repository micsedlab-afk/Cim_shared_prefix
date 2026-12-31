"""Generate any missing prefix caches with layer-wise weight access."""
from panel import *
from safetensors import safe_open
def layer(f,j):
 w.clear()
 for n in f.keys():
  if n.startswith('model.layers.'+str(j)+'.'):w[n.removeprefix('model.')]=f.get_tensor(n).float()
def stream(name,seq):
 with safe_open(str(D/'model.safetensors'),framework='pt')as f:
  x=F.embedding(seq[:P],f.get_tensor('model.embed_tokens.weight')).float()
  kk=[];vv=[]
  for j in range(24):
   layer(f,j)
   q,k,v=project(x,j,0);kk.append(k);vv.append(v)
   a=F.scaled_dot_product_attention(q[None],k.float().repeat_interleave(7,0)[None],v.float().repeat_interleave(7,0)[None],is_causal=True)[0]
   x=finish(x,a,j)
  w.clear()
 dest=C/(name+'.pt')
 if dest.exists():
  ids,ks,vs=t.load(dest,weights_only=True)
  assert t.equal(seq,ids)and t.equal(t.stack(kk),ks)and t.equal(t.stack(vv),vs)
 else:
  t.save((seq,t.stack(kk),t.stack(vv)),dest.with_suffix('.tmp'))
  dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':
 for name,seq in panel():
  if not (C/(name+'.pt')).exists() or name=='1661_02':
   stream(name,seq);print(name,'ok',flush=True)
