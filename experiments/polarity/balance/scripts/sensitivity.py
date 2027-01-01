"""Exploratory perturbations to the response and clipping threshold, without refitting."""
from envelope import *
def main(tag):
 rr=[];start=time.time();ms=masks(tag);pol=controls(tag);base=xp.plane.clone()
 assert base[0]==0 and (base[1:241]>base[:240]).all()
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in teacher(tag,False):
  n,m,_=a.shape;xp.M=m
  active=t.ones(P,dtype=t.bool);active[ix]=False
  f,gain=pol[g,'orig']
  ref=t.cat([exact,tail],-1).softmax(-1)[:,:,:P].double()
  for curve in ['nominal','linear']:
   xp.plane.copy_(base if curve=='nominal' else t.arange(len(base),dtype=t.double))
   u=[xp.planes(a*ms[g,k],b*ms[g,k])[0].amax(1).double()for k in ['orig','balance']]
   prev=None
   for frac in ([.9,1.,1.1]if curve=='nominal' else [1.]):
    fs=f*frac
    code,pk=classify(a,b,active,fs)
    assert (code[:,:,active]<4).all()
    forced=code==3
    if prev is not None:assert not (forced&~prev).any()
    prev=forced
    flags=[((z*(15./fs)+.5).floor()>15)&active for z in u]
    assert all(not ((forced&~x)|((code==0)&x)).any()for x in flags)
    val=dict(rows=active.sum().item()*m)
    def count(z):return z.sum((1,2))
    def mass(z):return (z*ref).sum((1,2))/m
    metrics=dict(forced=count(forced),orig=count(flags[0]),balance=count(flags[1]),orig_mass=mass(flags[0]),balance_mass=mass(flags[1]))
    for j,key in enumerate(names):
     rr.append(dict(window=key,curve=curve,frac=frac,group=g,**val,**{k:z[j].item()for k,z in metrics.items()}))
  xp.plane.copy_(base)
  if len(rr)%320==0:print(tag,g,round(time.time()-start,1),flush=True)
 write(tag+'_sensitivity',rr)
if __name__=='__main__':main(sys.argv[1])
