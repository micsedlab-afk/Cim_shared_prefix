"""Common-state controls with the same Q4/K4 integers, gain, full scale, V and prefix edges."""
from ranges import *
def local(tag):
 rr=[];start=time.time();ms=masks(tag);pol=controls(tag)
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in teacher(tag,False):
  n,m,_=a.shape;xp.M=m
  active=t.ones(P,dtype=t.bool);active[ix]=False
  f,gain=pol[g,'orig']
  rawdot=a@b.transpose(-1,-2)
  maxu=a.abs()@b.abs().transpose(-1,-2)
  for arm in ['orig','balance','stress','random']:
   signs0=ms[g,arm]
   aa=a*signs0;bb=b*signs0
   assert t.equal(rawdot,aa@bb.transpose(-1,-2))
   # Pair differences in ideal integer product units. Check the algebra and direct sums.
   x=aa@b.abs().transpose(-1,-2);y=a.abs()@bb.transpose(-1,-2)
   D=(x.square()+y.square())*.5
   energy=(maxu.square()+rawdot.square())*.25+D*.5
   if arm=='orig':
    check=sum((t.relu(i*aa)@t.relu(j*bb).transpose(-1,-2)).square()for i in [1,-1]for j in [1,-1])
    assert t.equal(check,energy)
   risk=D[:,:,active].double().sum((1,2))
   G=gram(a,b[:,active])
   assert risk.sum().item()==signs0.double().numpy()@G@signs0.double().numpy()
   z,peak=xp.planes(aa,bb)
   rounded=(z.double()*(15./f)+.5).floor().float()
   top=(rounded>15).any(1)
   def score(r):return r[:,0]+r[:,3]-r[:,1]-r[:,2]
   before=score(rounded)
   adc=score(rounded.clamp_max(15))
   assert t.equal(adc,xp.code(z,t.full((n,),f,dtype=t.double)))
   if arm=='orig':orig=adc;orig0=before
   big=(orig-adc).abs()>2
   rem=big&((orig0-before).abs()>2)
   logit=adc*(mult*(f*gain/15))
   logit[:,:,ix]=exact[:,:,ix]
   result=xp.att(logit,v,tail,sv)
   def sumkeys(r):return r[:,:,active].double().sum((1,2))
   clips=sumkeys(top);moved=sumkeys(big);remaining=sumkeys(rem)
   excess=sumkeys((adc-before).square())
   err=sumkeys((logit-exact).square())
   mse=(result-truth).double().square().mean((1,2))
   den=(result-d).double().square().mean((1,2))
   for j,name in enumerate(names):
    rr.append(dict(window=name,group=g,arm=arm,rows=m*int(active.sum()),risk=int(risk[j]),clips=int(clips[j]),excess=int(excess[j]),moved=int(moved[j]),remaining=int(remaining[j]),score=float(err[j]),mse=float(mse[j]),dense=float(den[j]),peak=peak))
   del z,rounded
  if len(rr)%320==0:print(tag,g,round(time.time()-start,1),flush=True)
 write(tag+'_local',rr)
 print(tag,'done',len(rr),round(time.time()-start,1))
if __name__=='__main__':local(sys.argv[1])
