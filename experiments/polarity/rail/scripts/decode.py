"""Full decoder. One fixed model, four comparators and an endpoint removal paired at fixed gain."""
from fit_endpoint import *
from holdout import holdout
from guarded import digital
arms=['dense','rdigital','old','uniform','endpoint','removed','udense','edense']
def policies():
 pol={(int(x['group']),x['arm']):(float(x['fs']),float(x['gain']),int(x['b'])) for x in read('policy')}
 for g,x in frozen().items():
  pol[g,'old']=pol[g,'rdigital']=float(x['fs']),1.,0
  pol[g,'removed']=(*pol[g,'endpoint'][:2],0)
 return pol
def test(name,seq,pol,settings):
 ids,K,V=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(seq,ids)
 with safe_open(str(D/'model.safetensors'),framework='pt') as f:
  x=t.cat([f.get_slice('model.embed_tokens.weight')[int(y):int(y)+1].float()for y in seq[P:P+16]])[None].repeat(len(arms),1,1)
  ms=signs();diag=[];capture=[]
  for j in range(24):
   layer(f,j)
   xp.M=M
   q,k,v,su,sv=inputs(x,j,K[j],V[j])
   d=t.empty_like(q)
   act=[p for p in range(len(q)) if p>=2 and 2*j+p%2 not in H7]
   other=[p for p in range(len(q)) if p not in act]
   hh=[p%2 for p in other]
   d[other]=dense(q[other],k[hh],v[hh],su[other],sv[other])
   for exact in [False,True]:
    ix=[p for p in act if (arms[p//2]=='rdigital')==exact]
    if not ix:continue
    h=[p%2 for p in ix];gid=[j*2+y for y in h];tags=[arms[p//2]for p in ix]
    mr=[pol[g,tag]for g,tag in zip(gid,tags)]
    fs=t.tensor([r[0]for r in mr],dtype=t.double)
    gain=t.tensor([r[1]for r in mr],dtype=t.double)
    boost=t.tensor([r[2]for r in mr],dtype=t.int32)
    limit=t.tensor([30+2*pol[g,'endpoint'if tag=='removed' else tag][2]for g,tag in zip(gid,tags)])[:,None]
    mask=ms[[int(settings[g]['mask']) for g in gid],None]
    a,sq=quant((q[ix]*mask)@H);b,sk=quant((k[h]*mask)@H)
    if exact:z=a@b.transpose(1,2);pk=0
    else:
     u,pk=planes(a,b)
     z=code(u,fs)
     hit=(u.double()*(15./fs)[:,None,None,None]>=14.5).float()
     z+=boost[:,None,None]*(hit[:,0]-hit[:,1]-hit[:,2]+hit[:,3])
     assert (z.abs().amax((1,2))<=limit[:,0]).all()
     del hit
    keep=t.ones((len(ix),P),dtype=t.uint8)
    indices=[slots('h7',i) for i in gid];size=max(map(len,indices))
    ts=t.full((len(ix),M,size),-t.inf);tv=t.zeros((len(ix),size,64))
    for m,idx in enumerate(indices):
     keep[m,idx]=0
     ts[m,:,:len(idx)]=(q[ix[m]]@k[h[m],idx].T)/8
     tv[m,:len(idx)]=v[h[m],idx]
    y,info=digital(z,fs*gain,sq,sk,v[h],t.cat((su[ix],ts),2),t.cat((sv[ix],tv),1),gid,['R']*len(ix),keep,t.zeros((len(ix),M)),exact,limit)
    d[ix]=y
    for m,tag in enumerate(tags):
     if tag=='endpoint' and name in ('1661_01','1228_01'):
      sel=keep[m].bool()
      c=(u[m,:,0,sel].double()*(15./float(fs[m]))+.5).floor().clamp_max(15).int()
      digit=sum(c[i]<<(4*i)for i in range(4))
      iq=int(info['iq'][m,0]);ik=info['ik'][m,sel];shift=int(info['sh'][m,0])
      reg=info['log'][m,0,sel].int()
      packed=t.stack([digit,digit*0+iq,ik,digit*0+int(boost[m]),digit*0+shift,reg],1)
      capture.append(packed.numpy().astype('<u2'))
     diag.append(dict(window=name,group=gid[m],arm=tag,peak_batch=pk,coeff=int(info['sc'][m]),clip=int(info['cl'][m]),maxshift=int(info['sh'][m].max())))
     assert not info['wt'][m,:,indices[m]].any()
    if not exact:del u
    del info,z
   x=finish(x,d.view(len(arms),14,L,64),j);w.clear()
  if capture:
   arr=np.concatenate(capture);assert arr.shape==(81920,6)
   arr.tofile(CACHE/(name+'.bin'))
  assert t.isfinite(x).all()
  target=seq[P+1:P+L+1];rows=[]
  w['norm.weight']=f.get_tensor('model.norm.weight').float()
  w['embed_tokens.weight']=f.get_tensor('model.embed_tokens.weight').float()
  for i,arm in enumerate(arms):
   lp=readout(x[i]).double().log_softmax(-1)
   if i==0:ref=lp
   if i==1:rd=lp
   nll=-lp[t.arange(L),target];kl=(ref.exp()*(ref-lp)).sum(-1)
   kd=(rd.exp()*(rd-lp)).sum(-1) if i else t.zeros(L)
   for m in range(L):
    rows.append(dict(window=name,arm=arm,position=m,nll=nll[m].item(),kl=kl[m].item(),kld=kd[m].item() if i else '',agree=int(lp[m].argmax()==ref[m].argmax()),correct=int(lp[m].argmax()==target[m])))
  w.clear()
 return rows,diag
if __name__=='__main__':
 pol=policies();settings=frozen()
 even='--even' in sys.argv
 tag='even'if even else'odd'
 a=[];b=[];begin=time.time()
 for name,seq in (panel()if even else holdout()):
  while not (C/(name+'.pt')).exists():
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError(name)
   time.sleep(2)
  dest=CACHE/('dec_'+name+'.json')
  if not dest.exists():
   pair=test(name,seq,pol,settings)
   dest.with_suffix('.tmp').write_text(json.dumps(pair));dest.with_suffix('.tmp').replace(dest)
  rows,diag=json.loads(dest.read_text());a+=rows;b+=diag
  write(tag+'_targets',a);write(tag+'_diag',b)
  print(name,time.time()-begin,'clips',sum(i['clip']+i['coeff']for i in diag),flush=True)
