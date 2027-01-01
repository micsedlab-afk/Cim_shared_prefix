"""Per-dot existence of a clipping and a nonclipping sign assignment."""
from ranges import *
import ctypes as ct
lib=ct.CDLL('./balance/build/cert.so');ptr=xp.ptr
def classify(a,b,active,f,limit=200000):
 n,m,_=a.shape;P=b.shape[1]
 qa=t.cat((a.relu(),(-a).relu()),1)
 ka=t.cat([(((b*i).relu().int()>>j)&1) for i in [1,-1] for j in range(3)],1).float()
 cnt=t.bmm(qa,ka.transpose(1,2))
 ai=a.to(t.int8).contiguous();bi=b.to(t.int8).contiguous();act=active.byte()
 result=t.full((n,m,P),255,dtype=t.uint8)
 worst=lib.certify(ptr(cnt),ptr(ai),ptr(bi),ptr(act),ptr(xp.plane),ct.c_double(f),n,m,P,ptr(result),limit)
 return result,worst
def run(tag):
 start=time.time();pol=controls(tag);rr=[];sign=masks(tag)
 for names,g,a,b,ix,*tup in teacher(tag,False):
  active=t.ones(P,dtype=t.bool);active[ix]=False
  f,gain=pol[g,'orig'];n,m,_=a.shape;xp.M=m
  cats,pk=classify(a,b,active,f)
  assert (cats[:,:,active]<=5).all()
  add=[]
  for key in ['orig','balance']:
   s=sign[g,key]
   data,peak=xp.planes(a*s,b*s)
   flags=((data.double()*(15./f)+.5).floor()>15).any(1)
   assert not (flags & (cats==0)).any() and not (~flags & (cats==3)).any()
   if key=='orig':
    assert not (flags & (cats==1)).any() and not (~flags&((cats==2)|(cats==5))).any()
   add.append(flags)
  for e,name in enumerate(names):
   c=cats[e][:,active];u,v=(i[e][:,active]for i in add)
   vals=t.bincount(c.long().flatten(),minlength=6).tolist()
   rr.append(dict(window=name,group=g,fs=f,peak_total=pk,**dict(zip(['never','safe_here','avoidable','forced','outside','unknown'],vals)),orig=int(u.sum()),balance=int(v.sum()),fixed=int((u&~v).sum()),induced=int((~u&v).sum()),bal_avoidable=int(((c==1)|(c==2))[v].sum())))
  if len(rr)%80==0:print(tag,g,round(time.time()-start,1),sum(i['unknown']for i in rr),flush=True)
 write(tag+'_exact',rr)
if __name__=='__main__':run(sys.argv[1])
