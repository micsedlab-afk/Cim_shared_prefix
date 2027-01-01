"""Stress the source extraction and fixed path offsets without refitting."""
from inputs_policy import *
import ctypes as ct,itertools
def stress(tag):
 import envelope as ev
 libs={k:ct.CDLL(str(CACHE/(k+'.so')))for k in ('low','mid','high')}
 base=xp.plane.clone();orig=ev.lib
 curves={}
 for bump in [-1,0,1]:
  anchors=base[:241:16].numpy().copy()
  anchors[1:]+=bump*4.2*192/670
  curves[bump]=t.tensor(np.interp(np.arange(len(base)),np.arange(0,241,16),anchors))
  assert (curves[bump][1:241]>curves[bump][:240]).all()
 assert np.allclose(curves[0],base,rtol=0,atol=1.e-13)
 pol,post=policies(tag);rr=[];now=time.time();corner={}
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in evaluation(tag):
  n,m,_=a.shape;xp.M=m;keep=t.ones(P,dtype=t.bool);keep[ix]=False
  byrange={}
  for arm in ['base','joint']:
   f,gain=pol[g,arm];s=post[g,arm]
   if f not in byrange:
    cats={}
    for name,bump,lib in [('low',-1,'low'),('diglow',-1,'mid'),('mid',0,'mid'),('dighigh',1,'mid'),('high',1,'high')]:
     xp.plane.copy_(curves[bump]);ev.lib=libs[lib]
     c,mx=ev.classify(a,b,keep,f)
     assert mx<=240 and (c[:,:,keep]<4).all()
     cats[name]=c==3
    for x,y in zip(list(cats.values()),list(cats.values())[1:]):assert not (x&~y).any()
    byrange[f]=cats
   cats=byrange[f]
   xp.plane.copy_(base);ev.lib=orig
   u,pk=xp.planes(a*s,b*s)
   raw=u.double()*(15./f)
   nominal=(raw+.5).floor()
   assert not (cats['mid']&~(nominal>15).any(1)).any()
   events={k:z.sum((1,2))for k,z in cats.items()}
   for j,name in enumerate(names):
    rr.append(dict(window=name,group=g,arm=arm,rows=m*int(keep.sum()),fs=f,**{k:int(z[j])for k,z in events.items()}))
   # The two branch choices per path are rounded before recombination.
   lo=raw.floor().float();hi=lo+1
   for idx,pattern in enumerate(itertools.product([0,1],repeat=4)):
    c=[(hi if bit else lo)[:,i] for i,bit in enumerate(pattern)]
    clip=((c[0]>15)|(c[1]>15)|(c[2]>15)|(c[3]>15))&keep
    code=[z.clamp_max(15)for z in c]
    score=(code[0]+code[3]-code[1]-code[2])*(mult*(f*gain/15))
    score[:,:,ix]=exact[:,:,ix]
    err=(xp.att(score,v,tail,sv)-truth).double().square().mean((1,2))
    hits=clip.sum((1,2))
    for j,name in enumerate(names):
     z=corner.setdefault((name,arm,idx),np.zeros(4))
     z+=np.array([float(err[j]),1,int(hits[j]),m*int(keep.sum())])
  if len(rr)%160==0:print(tag,g,round(time.time()-now,1),flush=True)
 save(tag+'_bounds',rr)
 save(tag+'_offsets',[dict(window=n,arm=u,corner=format(i,'04b'),mse=z[0]/z[1],clips=int(z[2]),rows=int(z[3]))for (n,u,i),z in corner.items()])
if __name__=='__main__':stress(sys.argv[1])
