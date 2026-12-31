from experiment import *
from design import *
widelib=ct.CDLL("./build/wide.so")
def digital(z,fs,sq,sk,V,su,sv,ids,arms,keep,offset,exact=True,max_code=30):
 n=len(z)
 factor=t.tensor([2 if (a.endswith(('B','R')) and i in unsafe) else 1 for a,i in zip(arms,ids)])[:,None]
 sq=sq*factor;sk=sk/factor
 rawq=(sq.double()*fs[:,None]*(4096./120)).round()
 rawk=(sk.double()*4096).round()
 q=rawq.clamp(0,65535).int();k=rawk.clamp(0,65535).int()
 out=t.empty_like(z);peak=t.empty((n,M,2,1))
 wide=exact=="wide"
 log=t.empty_like(z,dtype=t.int32 if wide else t.int16);ex=t.empty_like(z,dtype=t.uint16)
 bound=q.long()*k.amax(1,True).long()*max_code
 limits=65535*(16384<<t.arange(8,dtype=t.long))
 sh=t.bucketize(bound,limits,right=True).int()
 assert sh.max()<=7
 sh[t.tensor([not a.endswith('R') for a in arms])]=0
 clips=t.empty((n,M*2),dtype=t.int)
 # Half-tenth ranges use twice the numerator and denominator for the same integer division.
 fac=2 if exact and ((fs*10-(fs*10).round()).abs()>1.e-8).any() else 1
 f10=(fs*(10*fac)).round().int() if exact else t.zeros(n,dtype=t.int)
 if fac==2:z=z*2
 if exact:assert ((fs*(10*fac)-f10).abs()<1e-8).all() and (f10>0).all()
 fn=widelib.wide if wide else lib.scaled
 clip=fn(ptr(f10),ptr(keep),ptr(sh),ptr(clips),ptr(z),ptr(q),ptr(k),ptr(lut),M,n,ptr(out),ptr(peak),ptr(log),ptr(ex))
 if wide and 0 in ids and not (C/'fixture.npz').exists():
  ii=ids.index(0)
  np.savez(C/'fixture.npz',z=z[ii].numpy(),q=q[ii].numpy(),k=k[ii].numpy(),f10=f10[ii].numpy(),sh=sh[ii].numpy(),keep=keep[ii].numpy(),log=log[ii].numpy(),ex=ex[ii].numpy())
 scale=(V.abs().amax(1,True)/127).half().float()
 assert scale.min()>0
 vi=(V/scale).round().clamp(-127,127)
 peak+=offset[:,:,None,None]
 mx=t.maximum(peak.amax(2),su.amax(-1,True))
 tail=(su-mx).exp()
 coeff=(peak-mx[:,:,None,:]).exp()/3968
 # Exact integer partials prior to FP32 final merge
 w=out.view(n,M,2,1024).transpose(1,2).double()
 num=(w@vi.reshape(n,2,1024,64).double()).transpose(1,2)
 den=w.sum(-1,True).transpose(1,2)
 res=((num.float()*coeff).sum(2)*scale+tail@sv)/((den.float()*coeff).sum(2)+tail.sum(-1,True))
 assert clip==int(clips.sum())
 return res,dict(peak=peak,wt=out,sh=sh,cl=clips.sum(1),sc=(rawq>65535).sum(1)+(rawk>65535).sum(1),iq=q,ik=k,vi=vi,log=log,ex=ex,num=num,den=den,clip=clip,scaleclips=int((rawq>65535).sum()+(rawk>65535).sum()),qmax=rawq.max().item(),kmax=rawk.max().item())
