"""Exploratory attribution to the sign-invariant clipping floor in common dense states."""
from envelope import *
def main(tag):
 rr=[];start=time.time();ms=masks(tag);pol=controls(tag)
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in teacher(tag,False):
  n,m,_=a.shape;xp.M=m
  active=t.ones(P,dtype=t.bool);active[ix]=False
  f,gain=pol[g,'orig']
  cats,pk=classify(a,b,active,f)
  assert not ((cats==4)|(cats==5)).any()
  forced=cats==3
  p=t.cat([exact,tail],-1).softmax(-1)[:,:,:P].double()
  def mass(filter):return (p*filter).sum((1,2))/m
  ref_mass=mass(active);floor_mass=mass(forced)
  topidx=exact.masked_fill(~active,-t.inf).argmax(-1,True)
  top=forced.gather(2,topidx).sum((1,2))
  for arm in ['orig','balance']:
   s=ms[g,arm];z,peak=xp.planes(a*s,b*s)
   c=(z.double()*(15./f)+.5).floor().float()
   clipped=(c>15).any(1)&active
   assert not (forced&~clipped).any()
   if arm=='orig':original=clipped
   def score(codes):return (codes[:,0]+codes[:,3]-codes[:,1]-codes[:,2])*(mult*(f*gain/15))
   raw=score(c);adc=score(c.clamp_max(15))
   def error(r):
    r[:,:,ix]=exact[:,:,ix]
    z=xp.att(r,v,tail,sv)
    return (z-truth).double().square().mean((1,2))
   values=dict(active_mass=ref_mass,floor_mass=floor_mass,clipped_mass=mass(clipped),repaired_mass=mass(original&~clipped),new_mass=mass(clipped&~original),normal=error(adc),free_floor=error(t.where(forced,raw,adc)),free_other=error(t.where(forced,adc,raw)),free_all=error(raw))
   for j,name in enumerate(names):
    rr.append(dict(window=name,group=g,arm=arm,queries=m,top_forced=int(top[j]),forced=int(forced[j].sum()),clips=int(clipped[j].sum()),**{k:float(u[j])for k,u in values.items()}))
  if len(rr)%320==0:print(tag,g,round(time.time()-start,1),flush=True)
 write(tag+'_mass',rr)
if __name__=='__main__':main(sys.argv[1])
