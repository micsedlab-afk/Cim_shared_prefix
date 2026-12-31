from fit import *
from panel import panel
from itertools import islice
names=['dense','base','random','sign','scale','joint','digital']
def run(name,seq,choices,labels=names):
 ids,K,V=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(seq,ids)
 x=batch(seq,len(labels));diag=[]
 lutm=signs()
 for j in range(24):
  q,k,v,su,sv=inputs(x,j,K[j],V[j])
  d=t.empty_like(q)
  act=[p for p in range(len(q)) if p>=2 and 2*j+p%2 not in H7]
  other=[p for p in range(len(q)) if p not in act]
  hh=[p%2 for p in other]
  d[other]=dense(q[other],k[hh],v[hh],su[other],sv[other])
  b,sk=quant(k)
  for exact in [False,True]:
   ix=[p for p in act if (labels[p//2]=='digital')==exact]
   if not ix:continue
   h=[p%2 for p in ix];gid=[j*2+y for y in h]; arms=[labels[p//2] for p in ix]
   mr=[choices[str(g)][tag] for g,tag in zip(gid,arms)]
   fs=t.tensor([ranges(g)[r] for g,(_,r) in zip(gid,mr)],dtype=t.double)
   a,sq=quant(q[ix]); mask=lutm[[m for m,r in mr],None]
   aa=a*mask;bb=b[h]*mask
   if exact:z=a@b[h].transpose(1,2);pk=0
   else:
    # Bit-exact invariance check on each trajectory before unsigned conversion.
    assert t.equal(a@b[h].transpose(1,2),aa@bb.transpose(1,2))
    u,pk=planes(aa,bb);z=code(u,fs);del u
   keep=t.ones((len(ix),P),dtype=t.uint8)
   indices=[slots('h7',i) for i in gid];size=max(map(len,indices))
   ts=t.full((len(ix),M,size),-t.inf);tv=t.zeros((len(ix),size,64))
   for m,idx in enumerate(indices):
    keep[m,idx]=0
    ts[m,:,:len(idx)]=(q[ix[m]]@k[h[m],idx].T)/8
    tv[m,:len(idx)]=v[h[m],idx]
   y,info=digital(z,fs,sq,sk[h],v[h],t.cat((su[ix],ts),2),t.cat((sv[ix],tv),1),gid,['R']*len(ix),keep,t.zeros((len(ix),M)),exact)
   d[ix]=y
   for m,tag in enumerate(arms):
    if name in ['1661_02','1228_02'] and tag=='joint':
     # First query, both tiles. Preserve integer exponential and V before weighting.
     np.savez(C/f'trace_{name}_{gid[m]}.npz',ex=info['ex'][m,0].numpy(),v=info['vi'][m].numpy().astype('i1'),den=info['den'][m,0].numpy().astype('i8'),num=info['num'][m,0].numpy().astype('i8'))
    diag.append(dict(window=name,pair=gid[m],arm=tag,batch_max=pk,coeff=int(info['sc'][m]),clip=int(info['cl'][m])))
    assert not info['wt'][m,:,indices[m]].any()
   del info,z
  x=finish(x,d.view(len(labels),14,L,64),j)
 assert t.isfinite(x).all()
 target=seq[P+1:P+L+1];rows=[]
 for i,arm in enumerate(labels):
  lp=readout(x[i]).double().log_softmax(-1)
  if i==0:ref=lp
  nll=-lp[t.arange(L),target];kl=(ref.exp()*(ref-lp)).sum(-1)
  for m in range(L):
   rows.append(dict(window=name,arm=arm,position=m,nll=nll[m].item(),kl=kl[m].item(),agree=int(lp[m].argmax()==ref[m].argmax()),correct=int(lp[m].argmax()==target[m])))
 return rows,diag
if __name__=='__main__':
 load();begin=time.time();a=[];b=[];manifest=[]
 choices=json.load(open('results/choices.json'))
 for name,seq in islice(panel(),16):
  manifest.append(dict(window=name,sha256=hashlib.sha256(seq.numpy().tobytes()).hexdigest()))
  if os.getenv('WAIT_PREFILL'):
   while not (C/(name+'.pt')).exists():time.sleep(2)
  elif not (C/(name+'.pt')).exists():prep(name,seq)
  dest=C/('score_'+name+'.json')
  if not dest.exists():
   pair=run(name,seq,choices)
   dest.with_suffix('.tmp').write_text(json.dumps(pair));dest.with_suffix('.tmp').replace(dest)
  rows,diag=json.loads(dest.read_text());a+=rows;b+=diag
  print(name,time.time()-begin,'clips',sum(i['clip']+i['coeff']for i in diag),flush=True)
 save('targets',a);save('diag',b)
 (R/'test.json').write_text(json.dumps(manifest,indent=2))
