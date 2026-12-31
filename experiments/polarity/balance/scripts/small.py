"""SmolLM2-135M base. Keep FP32 arithmetic with FP16 K,V at the cache interface."""
import os,time,csv,hashlib,sys,json
from pathlib import Path
import torch as t
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
t.set_num_threads(int(os.environ.get('CPUS',1)))
t.set_grad_enabled(False)
SM=Path(os.environ.get('SMALL','balance/smodel'))
B=Path('balance/build');R=Path('balance/results')
P=2048;L=16;W={}
books=[74,514,36,1399,11,120,4300,2600]
def write(name,data):
 with (R/(name+'.csv')).open('w')as f:
  c=csv.DictWriter(f,fieldnames=data[0]);c.writeheader();c.writerows(data)
def read(name):return list(csv.DictReader((R/(name+'.csv')).open()))
def items(fit):
 tok=Tokenizer.from_file(str(SM/'tokenizer.json'))
 for book in ([1342,2701] if fit else books):
  path=Path(os.environ.get('DATA','data')) if fit else Path('transfer/build')
  u=(path/f'{book}.txt').read_text(encoding='utf-8-sig')
  start=u.index('*** START OF');body=u[start:].split('\n',1)[1].split('*** END OF')[0]
  ids=tok.encode(body,add_special_tokens=False).ids
  for i in ([3,5,7,9]if fit else[3]):
   a=i*4096;seq=t.tensor(ids[a:a+P+L+1])
   assert len(seq)==P+L+1,(book,len(ids))
   yield f's{book}_{i:02}',seq
def load():
 if W:return
 W.update({k.removeprefix('model.'):v.float()for k,v in load_file(str(SM/'model.safetensors')).items()})
 assert len(W)==272,len(W)
def norm(x,g):return x*t.rsqrt(x.square().mean(-1,True)+1.e-5)*g
def emb(seq):return F.embedding(seq,W['embed_tokens.weight'])
def readout(x):return F.linear(norm(x,W['norm.weight']),W['embed_tokens.weight'])
def project(x,j,start,rounded=True):
 pref=f'layers.{j}.'
 u=norm(x,W[pref+'input_layernorm.weight'])
 def proj(n):return F.linear(u,W[pref+'self_attn.'+n+'_proj.weight']).unflatten(-1,(-1,64)).transpose(-2,-3)
 ang=t.outer(t.arange(start,start+x.size(-2)).float(),1./(1e5**(t.arange(0,64,2).float()/64)))
 co,si=ang.cos(),ang.sin()
 def rot(y):
  a,b=y.chunk(2,-1)
  return t.cat([a*co-b*si,a*si+b*co],-1)
 k,v=rot(proj('k')),proj('v')
 return rot(proj('q')),k.half() if rounded else k,v.half() if rounded else v
def finish(x,a,j):
 mat=lambda k:W[f'layers.{j}.'+k+'.weight']
 x=x+F.linear(a.transpose(-2,-3).flatten(-2),mat('self_attn.o_proj'))
 u=norm(x,mat('post_attention_layernorm'))
 return x+F.linear(F.silu(F.linear(u,mat('mlp.gate_proj')))*F.linear(u,mat('mlp.up_proj')),mat('mlp.down_proj'))
def forward(seq,rounded=True):
 x=emb(seq);kk=[];vv=[]
 for j in range(30):
  q,k,v=project(x,j,0,rounded);kk.append(k);vv.append(v)
  a=F.scaled_dot_product_attention(q[None],k.float().repeat_interleave(3,0)[None],v.float().repeat_interleave(3,0)[None],is_causal=True)[0]
  x=finish(x,a,j)
 return x,t.stack(kk),t.stack(vv)
def sha(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
if __name__=='__main__':
 load();begin=time.time();out=[]
 for n,s in list(items(True))+list(items(False)):
  dest=B/(n+'.pt')
  if not dest.exists():
   x,k,v=forward(s[:P])
   assert t.isfinite(x).all()
   t.save((s,k,v),dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
  a,k,v=t.load(dest,weights_only=True);assert t.equal(a,s)
  out.append(dict(window=n,token=sha(s),K=sha(k),V=sha(v)))
  print(n,round(time.time()-begin,1),flush=True)
 write('small_inputs',out)
