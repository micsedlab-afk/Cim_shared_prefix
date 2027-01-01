"""Exploratory post-test decomposition on the same saved states. No new selection."""
from inputs_policy import *
def factorial(tag):
 pol,post=policies(tag);rr=[];now=time.time()
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in evaluation(tag):
  n,m,_=a.shape;xp.M=m;keep=t.ones(P,dtype=t.bool);keep[ix]=False
  ref=t.cat((exact,tail),-1).softmax(-1)[:,:,:P].double()
  for mask in ['base','joint']:
   s=post[g,mask];assert t.equal(a@b.transpose(-1,-2),(a*s)@(b*s).transpose(-1,-2))
   u,peak=xp.planes(a*s,b*s)
   for scale in ['base','joint']:
    f,gain=pol[g,scale]
    clips=((u.double()*(15./f)+.5).floor()>15).any(1)&keep
    score=xp.code(u,t.full((n,),f,dtype=t.double))*(mult*(f*gain/15))
    score[:,:,ix]=exact[:,:,ix]
    err=xp.att(score,v,tail,sv)-truth
    stats=dict(clips=clips.sum((1,2)),mass=(clips*ref).sum((1,2))/m,mse=err.double().square().mean((1,2)),score=(score-exact).double().square().sum((1,2)))
    for i,name in enumerate(names):
     rr.append(dict(window=name,group=g,mask=mask,scale=scale,rows=m*int(keep.sum()),**{k:z[i].item()for k,z in stats.items()}))
  if len(rr)%320==0:print(tag,g,round(time.time()-now,1),flush=True)
 save(tag+'_factorial',rr)
if __name__=='__main__':factorial(sys.argv[1])
