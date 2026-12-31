"""Replication on the old panel, matched ADC controls and digitization perturbations."""
from extra import *
from panel import panel
def later():
 tok=Tokenizer.from_file(str(D/'tokenizer.json'))
 for book,start,offsets in [(1342,'It is a truth universally acknowledged',range(20,28)),(2701,'Call me Ishmael.',range(16,24))]:
  raw=(D/f'{book}.txt').read_text(encoding='utf-8-sig')
  ids=tok.encode(raw[raw.index(start):],add_special_tokens=False).ids
  for i in offsets:
   a=i*4096;yield f'{book}_{i:02d}',t.tensor(ids[a:a+P+S+1],dtype=t.long)
def make_choices():
 best=json.load(open('results/choices.json'))
 arr=np.full((48,32,3),np.nan)
 for i in csv.DictReader(open('results/loss.csv')):arr[int(i['group']),int(i['mask']),int(i['range_id'])]=float(i['loss'])
 rr=list(csv.DictReader(open('results/range_grid.csv')))
 policy={}
 for g,z in best.items():
  g=int(g)
  u=z['scale'][1];v=z['joint'][1]
  f96=min((x for x in rr if int(x['group'])==g),key=lambda x:float(x['mse']))
  policy[g]=dict(base=(0,fs0[g]),sign=(z['sign'][0],fs0[g]),scale=(0,ranges(g)[u]),joint=(z['joint'][0],ranges(g)[v]),locked=(int(arr[g,:,u].argmin()),ranges(g)[u]),without=(0,ranges(g)[v]),fine=(0,float(f96['fs'])))
 return policy
def run(names,policy,kind):
 ids=[];KK=[];VV=[]
 for name in names:
  while not (C/(name+'.pt')).exists():
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError(name)
   time.sleep(2)
  seq,ks,vs=t.load(C/(name+'.pt'),weights_only=True)
  ids.append(int(seq[P]));KK.append(ks);VV.append(vs)
 rr=[];mc=[];ms=signs();xp.M=7
 curves={}
 for change in (0,-4.2,4.2):
  y=np.array(json.load(open('response.json'))['plane_mV'])
  y[1:]+=change
  curves[change]=t.tensor(np.interp(np.arange(449),np.arange(0,241,16),y/(670./192.)))
 with safe_open(str(D/'model.safetensors'),framework='pt') as f:
  x=t.stack([f.get_slice('model.embed_tokens.weight')[i:i+1].float() for i in ids])
  for j in range(24):
   layer(f,j)
   qq,ky,vy=project(x,j,P)
   nxt=[]
   for ix,name in enumerate(names):
    K=KK[ix][j].float();V=VV[ix][j].float()
    q=qq[ix].reshape(2,7,64);su=q@ky[ix].float().transpose(1,2)/8;sv=vy[ix].float()
    dense_score=q@K.transpose(1,2)/8;d=att(dense_score,V,su,sv);nxt.append(d)
    for h in range(2):
     g=2*j+h
     if g in H7:continue
     labels=list(policy[g]);pairs=list(policy[g].values());n=len(labels)
     m=ms[[z[0]for z in pairs],None];fs=t.tensor([z[1]for z in pairs],dtype=t.double)
     a,sq=quant(q[h]);b,sk=quant(K[h]);signed=a@b.T
     assert t.equal((a*m)@(b*m).transpose(1,2),signed.expand(n,-1,-1))
     active=t.ones(P,dtype=t.bool);active[slots('h7',g)]=False
     # Count once, then apply three possible curves to the same partial products.
     aq,bk=a*m,b*m
     qa=t.cat((aq.relu(),(-aq).relu()),1)
     ka=t.cat([(((bk*i).relu().int()>>bit)&1) for i in [1,-1] for bit in range(3)],1).float()
     cnt=t.bmm(qa,ka.transpose(1,2))
     u=t.empty((n,4,7,P))
     for change,curve in curves.items():
      pk=lib.convert(ptr(cnt),ptr(curve),n,7,P,ptr(u));assert pk<=240
      z=code(u,fs)
      sc=z*(fs.float()/120)[:,None,None]*sq[None,:,None]*sk
      sc[:,:,~active]=dense_score[h][:,~active]
      truth=att(sc,V[h],su[h].expand(n,-1,-1),sv[h])
      mse=(truth-d[h]).square().mean((1,2))
      rr.append(dict(panel=kind,window=name,group=g,mV=change,**dict(zip(labels,mse.tolist()))))
      if change!=0 or kind!='new':continue
      mm=m[:2]
      ideal=t.stack([(a*mm*i).relu()@(b*mm*k).relu().transpose(1,2)for i in [1,-1]for k in [1,-1]],1).contiguous()
      assert t.equal(ideal[:,0]-ideal[:,1]-ideal[:,2]+ideal[:,3],signed.expand(2,-1,-1))
      za=code(ideal,fs[:2])
      unclipped=(ideal.double()*(15/fs[:2])[:,None,None,None]+.5).floor().amax(1)<=15
      gap=(z[1]-z[0]).abs()[:,active]
      gu=(za[1]-za[0]).abs()[:,active];ok=unclipped[0,:,active]&unclipped[1,:,active]
      assert gap.max()<=30 and (gu[ok]<=2).all()
      # Classify with the actual half-up rule before clipping of the four partials.
      raw=(u[:2].double()*(15/fs[:2])[:,None,None,None]+.5).floor()
      clip=(raw>15).any(1)[:,:,active].any(0)
      unc=raw[:,0]-raw[:,1]-raw[:,2]+raw[:,3]
      guc=(unc[1]-unc[0]).abs()[:,active]
      assert t.equal(gap[~clip],guc[~clip])
      mc.append(dict(clipped=int(clip.sum()),clipped_gt2=int(((gap>2)&clip).sum()),nominal_only_gt2=int(((gap>2)&(guc<=2)).sum()),linear_clipped_gt2=int((gu>2).sum()),unbounded_gt2=int((guc>2).sum()),window=name,group=g,total=gap.numel(),changed=int((gap>0).sum()),beyond2=int((gap>2).sum()),max_delta=int(gap.max()),ideal_unclipped=int(ok.sum()),ideal_max=int(gu[ok].max()) if ok.any() else 0,peak=pk,**dict(zip(labels[:4],mse[:4].tolist()))))
   x=finish(x,t.stack(nxt).reshape(len(ids),14,1,64),j)
   w.clear()
 return rr,mc
if __name__=='__main__':
 pol=make_choices();old=list(later());tests=list(panel())
 assert len(old)==len(tests)==16
 digest=json.load(open('frozen/repeat_windows.json'))
 for (n,s),r in zip(old,digest,strict=True):
  assert r['window']==n and hashlib.sha256(s.numpy().tobytes()).hexdigest()==r['sha256']
 if not all((C/(n+'.pt')).exists()for n,_ in old):
  load()
  for name,seq in old:
   if not (C/(name+'.pt')).exists():prep(name,seq)
  w.clear()
 a=[];b=[];begin=time.time()
 for kind,items in [('prior',old),('new',tests)]:
  for i in (0,4,8,12):
   names=[n for n,_ in items[i:i+4]]
   dest=C/('sensitivity_'+names[0]+'.json')
   if not dest.exists():
    result=run(names,pol,kind)
    dest.with_suffix('.tmp').write_text(json.dumps(result));dest.with_suffix('.tmp').replace(dest)
   for n,seq in items[i:i+4]:assert t.equal(seq,t.load(C/(n+'.pt'),weights_only=True)[0])
   r,local=json.loads(dest.read_text());a+=r;b+=local
   save('sensitivity',a)
   if b:save('mechanism',b)
   print(names[0],len(a),time.time()-begin,flush=True)
