"""Dense causal prefill and independent teacher-forced suffix. Qwen2.5 0.5B base only."""
from pathlib import Path
import hashlib,os,time,json,sys
import torch as t
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
t.set_num_threads(int(os.getenv('CPUS','6')));t.set_num_interop_threads(1);t.set_grad_enabled(False)
D=Path(os.environ.get('DATA','data')); C=Path('build');C.mkdir(exist_ok=True)
R=Path('results');R.mkdir(exist_ok=True)
P=2048;S=64
w={}
def load():
 global w
 for line in Path('inputs.sha256').read_text().splitlines():
  sha,name=line.split(); h=hashlib.sha256()
  with (D/name).open('rb') as f:
   for part in iter(lambda:f.read(1<<20),b''):h.update(part)
  assert sha==h.hexdigest(),name
 w.update({k.removeprefix('model.'):v.float() for k,v in load_file(str(D/'model.safetensors')).items()})
 assert len(w)==290
def windows():
 tok=Tokenizer.from_file(str(D/'tokenizer.json'))
 for book,start,offsets in [(1342,'It is a truth universally acknowledged',range(12,20)),(2701,'Call me Ishmael.',range(8,16))]:
  raw=(D/f'{book}.txt').read_text(encoding='utf-8-sig')
  ids=tok.encode(raw[raw.index(start):],add_special_tokens=False).ids
  for i in offsets:
   a=i*4096;seq=t.tensor(ids[a:a+P+S+1],dtype=t.long)
   assert len(seq)==P+S+1
   yield ('cal' if i<4 and book==1342 else 'held' if book==1342 else 'transfer'),f'{book}_{i:02d}',seq
def norm(x,g):return x*t.rsqrt(x.square().mean(-1,True)+1.e-6)*g
def emb(ids):return F.embedding(ids,w['embed_tokens.weight'])
def readout(x):return F.linear(norm(x,w['norm.weight']),w['embed_tokens.weight'])
def project(x,j,start,kv16=True):
 pref=f'layers.{j}.'
 u=norm(x,w[pref+'input_layernorm.weight'])
 def proj(n):
  k=pref+'self_attn.'+n+'_proj'
  return F.linear(u,w[k+'.weight'],w[k+'.bias']).unflatten(-1,(-1,64)).transpose(-2,-3)
 ang=t.outer(t.arange(start,start+x.size(-2)).float(),1./(1e6**(t.arange(0,64,2).float()/64)))
 co,si=ang.cos(),ang.sin()
 def rot(y):
  a,b=y.chunk(2,-1)
  return t.cat([a*co-b*si,a*si+b*co],-1)
 k,v=rot(proj('k')),proj('v')
 return rot(proj('q')),k.half() if kv16 else k,v.half() if kv16 else v
def finish(x,a,j):
 W=lambda n:w[f'layers.{j}.'+n+'.weight']
 x=x+F.linear(a.transpose(-2,-3).flatten(-2),W('self_attn.o_proj'))
 u=norm(x,W('post_attention_layernorm'))
 return x+F.linear(F.silu(F.linear(u,W('mlp.gate_proj')))*F.linear(u,W('mlp.up_proj')),W('mlp.down_proj'))
def prep(name,seq):
 x=emb(seq[:P]);kk=[];vv=[]
 for j in range(24):
  q,k,v=project(x,j,0);kk.append(k);vv.append(v)
  a=F.scaled_dot_product_attention(q[None],k.float().repeat_interleave(7,0)[None],v.float().repeat_interleave(7,0)[None],is_causal=True)[0]
  x=finish(x,a,j)
 dest=C/(name+'.pt')
 t.save((seq,t.stack(kk),t.stack(vv)),dest.with_suffix('.tmp'))
 dest.with_suffix('.tmp').replace(dest)
if __name__=='__main__':
 start=time.monotonic();load();manifest=[]
 for split,name,seq in windows():
  manifest.append(dict(split=split,window=name,start=int(name.split('_')[1])*4096,sha256=hashlib.sha256(seq.numpy().tobytes()).hexdigest()))
  if not (C/(name+'.pt')).exists():prep(name,seq)
  print(name,round(time.monotonic()-start,1),flush=True)
 (R/'windows.json').write_text(json.dumps(manifest,indent=2))
