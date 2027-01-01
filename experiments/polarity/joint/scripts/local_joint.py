"""Paired output, exposure and score errors on the new passages."""
from inputs_policy import *
def local(tag):
 pol,post=policies(tag);rr=[];now=time.time()
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in evaluation(tag):
  n,m,_=a.shape;xp.M=m;keep=t.ones(P,dtype=t.bool);keep[ix]=False
  ref=t.cat((exact,tail),-1).softmax(-1)[:,:,:P].double()
  for arm in arms:
   f,gain=pol[g,arm];s=post[g,arm]
   assert t.equal(a@b.transpose(-1,-2),(a*s)@(b*s).transpose(-1,-2))
   u,peak=xp.planes(a*s,b*s)
   clips=((u.double()*(15./f)+.5).floor()>15).any(1)&keep
   score=xp.code(u,t.full((n,),f,dtype=t.double))*(mult*(f*gain/15))
   score[:,:,ix]=exact[:,:,ix]
   result=xp.att(score,v,tail,sv)
   stats=dict(clips=clips.sum((1,2)),mass=(clips*ref).sum((1,2))/m,mse=(result-truth).double().square().mean((1,2)),score=(score-exact).double().square().sum((1,2)))
   for i,name in enumerate(names):
    rr.append(dict(window=name,group=g,arm=arm,rows=m*int(keep.sum()),peak=peak,**{k:z[i].item()for k,z in stats.items()}))
  if len(rr)%480==0:print(tag,g,round(time.time()-now,1),flush=True)
 save(tag+'_local',rr)
if __name__=='__main__':local(sys.argv[1])
