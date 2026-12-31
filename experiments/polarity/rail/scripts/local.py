"""Measure conversion at common teacher states. Logit moments test the paired error identity."""
from decode import *
def settings():
 pol=policies();a=read('search')
 for g in groups:
  grid=[r for r in a if int(r['group'])==g]
  for tag,sub in [('nested',[r for r in grid if int(r['endpoint']) and not int(r['b'])]),('range',[r for r in grid if int(r['uniform']) and float(r['gain'])==1.])]:
   r=min(sub,key=lambda i:float(i['digital']))
   pol[g,tag]=(float(r['fs']),float(r['gain']),0)
  pol[g,'nogain']=(pol[g,'uniform'][0],1.,0)
 return pol
def run(items,kind):
 pol=settings();arms0=arms[2:]+['nested','range','nogain']
 r=[];mom=[];start=time.time()
 assert len(items)==16
 for j in (0,8):
  batch=items[j:j+8];n=len(batch)
  while not all((C/(w+'.pt')).exists()for w,_ in batch):
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError('missing caches')
   time.sleep(2)
  for change in (0,-4.2,4.2):
   yy=np.array(json.load(open('response.json'))['plane_mV'])
   yy[1:]+=change
   xp.plane=t.tensor(np.interp(np.arange(449),np.arange(0,241,16),yy/(670./192.)))
   for tup in cache(batch,frozen()):
    g,u,mult,exact,ix,v,tail,sv,truth,d,peak=tup
    choices=sorted({pol[g,a]for a in arms0})
    fit=dict(evaluate(tup,choices))
    for a0 in arms0:
     for e,(name,_) in enumerate(batch):
      val=fit[pol[g,a0]][e]
      r.append(dict(panel=kind,window=name,group=g,mV=change,arm=a0,conversion=val[0],dense=val[1],digital=float((truth[e]-d[e]).square().mean()),peak=peak))
    if change:continue
    f,gain,b=pol[g,'endpoint'];a,hit=signed(u,f)
    active=t.ones(P,dtype=t.bool);active[ix]=False
    delta=(mult.double()*gain*f/15)[:,:,active]
    err=exact[:,:,active].double()-a[:,:,active]*delta
    x=hit[:,:,active]*delta
    y=err-b*x
    aa=(x*x).sum((1,2));h=(x*err).sum((1,2))
    before=err.square().sum((1,2));after=y.square().sum((1,2))
    assert t.allclose(after-before,b*b*aa-2*b*h,rtol=1.e-10,atol=1.e-9)
    z=(u.double()*(15./f)+.5).floor()[:,:,:,active]
    top=(z>=15).any(1);true_sat=(z>15).any(1)
    for e,(name,_) in enumerate(batch):
     mom.append(dict(panel=kind,window=name,group=g,b=b,count=x[e].numel(),rail=int(top[e].sum()),saturated=int(true_sat[e].sum()),imbalance=int((x[e]!=0).sum()),moved=int(((x[e]!=0)&(b!=0)).sum()),before=float(before[e]),after=float(after[e]),A=float(aa[e]),B=float(h[e])))
   print(kind,j,change,round(time.time()-start,1),len(r),flush=True)
 write(kind+'_local',r);write(kind+'_moments',mom)
if __name__=='__main__':
 run(list(panel()),'even')
 run(list(holdout()),'odd')
