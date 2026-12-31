"""Exploratory full decoder control. One layer at a time for bounded host memory."""
from rotation import H
from stress import *
arms=['dense','locked','fine','rotate','scale','joint','digital']
factorial='--factorial' in sys.argv
if factorial:arms=['dense','rotate','rdigital','aligned','adigital','digital','fine']
def test(name,seq,pol):
 ids,K,V=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(seq,ids)
 with safe_open(str(D/'model.safetensors'),framework='pt') as f:
  x=t.cat([f.get_slice('model.embed_tokens.weight')[int(y):int(y)+1].float()for y in seq[P:P+16]])[None].repeat(len(arms),1,1)
  ms=signs();diag=[]
  for j in range(24):
   layer(f,j)
   q,k,v,su,sv=inputs(x,j,K[j],V[j])
   d=t.empty_like(q)
   act=[p for p in range(len(q)) if p>=2 and 2*j+p%2 not in H7]
   other=[p for p in range(len(q)) if p not in act]
   hh=[p%2 for p in other]
   d[other]=dense(q[other],k[hh],v[hh],su[other],sv[other])
   for exact in [False,True]:
    ix=[p for p in act if (arms[p//2].endswith('digital'))==exact]
    if not ix:continue
    h=[p%2 for p in ix];gid=[j*2+y for y in h];tags=[arms[p//2]for p in ix]
    mr=[pol[g][tag]for g,tag in zip(gid,tags)]
    fs=t.tensor([r for _,r in mr],dtype=t.double)
    mask=ms[[m for m,r in mr],None]
    query=q[ix]*mask;key=k[h]*mask
    ri=[i for i,n in enumerate(tags) if n in ('rotate','rdigital')]
    if ri:query[ri]=query[ri]@H;key[ri]=key[ri]@H
    a,sq=quant(query);b,sk=quant(key)
    if exact:z=a@b.transpose(1,2);pk=0
    else:
     u,pk=planes(a,b);z=code(u,fs);del u
    keep=t.ones((len(ix),P),dtype=t.uint8)
    indices=[slots('h7',i) for i in gid];size=max(map(len,indices))
    ts=t.full((len(ix),M,size),-t.inf);tv=t.zeros((len(ix),size,64))
    for m,idx in enumerate(indices):
     keep[m,idx]=0
     ts[m,:,:len(idx)]=(q[ix[m]]@k[h[m],idx].T)/8
     tv[m,:len(idx)]=v[h[m],idx]
    y,info=digital(z,fs,sq,sk,v[h],t.cat((su[ix],ts),2),t.cat((sv[ix],tv),1),gid,['R']*len(ix),keep,t.zeros((len(ix),M)),exact)
    d[ix]=y
    for m,tag in enumerate(tags):
     diag.append(dict(window=name,pair=gid[m],arm=tag,batch_max=pk,coeff=int(info['sc'][m]),clip=int(info['cl'][m])))
     assert not info['wt'][m,:,indices[m]].any()
    del info,z
   x=finish(x,d.view(len(arms),14,L,64),j)
   w.clear()
  assert t.isfinite(x).all()
  target=seq[P+1:P+L+1];rows=[]
  w['norm.weight']=f.get_tensor('model.norm.weight').float()
  w['embed_tokens.weight']=f.get_tensor('model.embed_tokens.weight').float()
  for i,arm in enumerate(arms):
   lp=readout(x[i]).double().log_softmax(-1)
   if i==0:ref=lp
   nll=-lp[t.arange(L),target];kl=(ref.exp()*(ref-lp)).sum(-1)
   for m in range(L):
    rows.append(dict(window=name,arm=arm,position=m,nll=nll[m].item(),kl=kl[m].item(),agree=int(lp[m].argmax()==ref[m].argmax()),correct=int(lp[m].argmax()==target[m])))
  w.clear()
 return rows,diag
if __name__=='__main__':
 pol=make_choices()
 choices=list(csv.DictReader(open('results/rotation_grid.csv')))
 for g,v in pol.items():
  r=min((r for r in choices if int(r['group'])==g),key=lambda x:float(x['mse']))
  v['rotate']=(int(r['mask']),float(r['fs']))
  v['digital']=v['base']
  v['rdigital']=v['rotate']
  v['aligned']=v['adigital']=(0,v['rotate'][1])
 prefix='factor_' if factorial else 'extra_'
 a=[];b=[];begin=time.time()
 for name,seq in panel():
  while not (C/(name+'.pt')).exists():
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError(name)
   time.sleep(2)
  dest=C/(prefix+name+'.json')
  if not dest.exists():
   pair=test(name,seq,pol)
   dest.with_suffix('.tmp').write_text(json.dumps(pair));dest.with_suffix('.tmp').replace(dest)
  rows,diag=json.loads(dest.read_text());a+=rows;b+=diag
  save(prefix+'targets',a);save(prefix+'diag',b)
  print(name,time.time()-begin,'clips',sum(i['clip']+i['coeff']for i in diag),flush=True)
