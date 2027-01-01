"""Full propagation through all layers with a shared dense prefill."""
from inputs_policy import *
import json
def test(tag,n,s,pol,weights,post):
 layers,h,r,mod=shape(tag)
 arms=['dense','rdigital','base','fixed','retuned','pair','joint','random']
 a,keys,values=t.load(CACHE/(n+'.pt'),weights_only=True);assert t.equal(s,a)
 x=mod.emb(s[P:P+L])[None].repeat(len(arms),1,1)
 diag={k:dict(window=n,arm=k,groups=0,coeff=0,clip=0,peak_batch=0,maxshift=0) for k in arms[1:]}
 M=r*L;xp.M=guarded.M=M
 guarded.unsafe={0,1,3,16} if tag=='q'else set()
 for j in range(layers):
  q,su,sv=inp(tag,x,j);k=keys[j].float();v=values[j].float()
  d=t.empty_like(q)
  act=[p for p in range(len(q))if p>=h and j*h+p%h in weights]
  other=[p for p in range(len(q)) if p not in act];hh=[p%h for p in other]
  d[other]=xp.dense(q[other],k[hh],v[hh],su[other],sv[other])
  for exact in (False,True):
   ix=[p for p in act if (arms[p//h]=='rdigital')==exact]
   if not ix:continue
   heads=[p%h for p in ix];gid=[j*h+y for y in heads];tags=[arms[p//h]for p in ix]
   params=[pol[g,u]for g,u in zip(gid,tags)]
   fs=t.tensor([p[0]for p in params],dtype=t.double);gain=t.tensor([p[1]for p in params],dtype=t.double)
   sign=t.stack([weights[g]for g in gid])[:,None]
   qa,sq=quant((q[ix]*sign)@H);kb,sk=quant((k[heads]*sign)@H)
   if exact:z=qa@kb.transpose(1,2);peak=0
   else:
    mask=t.stack([post[g,u] for g,u in zip(gid,tags)])[:,None]
    aa=qa*mask;bb=kb*mask
    assert t.equal(qa@kb.transpose(1,2),aa@bb.transpose(1,2))
    raw,peak=xp.planes(aa,bb);z=xp.code(raw,fs);del raw
   indices=[blocks(tag,g)for g in gid];size=max(map(len,indices))
   keep=t.ones((len(ix),P),dtype=t.uint8)
   ts=t.full((len(ix),M,size),-t.inf);tv=t.zeros((len(ix),size,64))
   for m,idx in enumerate(indices):
    keep[m,idx]=0;ts[m,:,:len(idx)]=(q[ix[m]]@k[heads[m],idx].T)/8
    tv[m,:len(idx)]=v[heads[m],idx]
   y,info=guarded.digital(z,fs*gain,sq,sk,v[heads],t.cat((su[ix],ts),2),t.cat((sv[ix],tv),1),gid,['R']*len(ix),keep,t.zeros((len(ix),M)),exact,30)
   d[ix]=y
   for m,u in enumerate(tags):
    row=diag[u];row['groups']+=1;row['coeff']+=int(info['sc'][m]);row['clip']+=int(info['cl'][m])
    row['peak_batch']=max(row['peak_batch'],peak);row['maxshift']=max(row['maxshift'],int(info['sh'][m].max()))
    assert not info['wt'][m,:,indices[m]].any()
   del info,z
  x=mod.finish(x,d.view(len(arms),r*h,L,64),j)
 assert t.isfinite(x).all()
 target=s[P+1:P+L+1];rows=[]
 for i,arm in enumerate(arms):
  lp=mod.readout(x[i]).double().log_softmax(-1)
  if i==0:ref=lp
  if i==1:rd=lp
  nll=-lp[t.arange(L),target];kl=(ref.exp()*(ref-lp)).sum(-1)
  kd=(rd.exp()*(rd-lp)).sum(-1)if i else None
  for m in range(L):
   rows.append(dict(window=n,arm=arm,position=m,nll=float(nll[m]),kl=float(kl[m]),kld=float(kd[m])if i else'',agree=int(lp[m].argmax()==ref[m].argmax()),correct=int(lp[m].argmax()==target[m])))
 return rows,list(diag.values())
def run(tag):
 t.set_num_threads(1);load(tag);weights=basis(tag);pol,post=policies(tag)
 a=[];b=[];begin=time.time()
 for n,s in passages(tag):
  path=CACHE/('dec_'+n+'.json')
  if not path.exists():
   pair=test(tag,n,s,pol,weights,post)
   path.with_suffix('.tmp').write_text(json.dumps(pair));path.with_suffix('.tmp').replace(path)
  rows,diag=json.loads(path.read_text());a+=rows;b+=diag
  print(n,round(time.time()-begin,1),sum(i['clip']+i['coeff']for i in diag),flush=True)
 save(tag+'_targets',a);save(tag+'_diag',b)
if __name__=='__main__':run(sys.argv[1])
