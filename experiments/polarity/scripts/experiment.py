from model import *
import numpy as np,ctypes as ct,csv
lib=ct.CDLL('./build/path.so')
L=16;M=7*L
grid=[24.,32.,48.,64.,81.2,108.,144.3,187.65,224.,256.,320.,400.]
# Lookup support is checked at run time, with padded storage only for safe error handling
plane=t.tensor(np.interp(np.arange(449),np.arange(0,241,16),np.array(json.load(open('response.json'))['plane_mV'])/(670./192.)))
lut=t.tensor(np.rint(63488*np.exp(-np.arange(257)/16)),dtype=t.int)
def ptr(x):
 assert x.is_contiguous()
 return ct.c_void_p(x.data_ptr())
def save(stem,rr):
 with open(R/(stem+'.csv'),'w') as f:
  o=csv.DictWriter(f,fieldnames=rr[0]);o.writeheader();o.writerows(rr)
def quant(x):
 s=x.abs().amax(-1)/7
 return (x/s.clamp_min(1e-16)[...,None]).round().clamp(-7,7),s
def planes(q,k):
 n=q.size(0)
 qa=t.cat((q.relu(),(-q).relu()),1)
 ka=t.cat([(((k*i).relu().int()>>b)&1) for i in [1,-1] for b in range(3)],1).float()
 cnt=t.bmm(qa,ka.transpose(1,2))
 u=t.empty((n,4,M,P))
 peak=lib.convert(ptr(cnt),ptr(plane),n,M,P,ptr(u))
 assert peak<=240,peak
 return u,peak
def code(u,fs):
 zz=t.empty((len(u),M,P))
 assert fs.dtype==t.float64 and len(fs)==len(u)
 lib.adc(ptr(u),ptr(zz),len(u),M*P,ptr(fs))
 return zz
def batch(seq,arms=1):
 return emb(seq[P:P+L]).unsqueeze(0).repeat(arms,1,1)
def inputs(x,j,k,v):
 A=len(x);q,ks,vs=project(x,j,P)
 q=q.reshape(2*A,M,64)
 su=(q.reshape(-1,7,L,64)@ks.float().reshape(-1,1,L,64).transpose(-1,-2))/8
 su=su.masked_fill(t.ones(L,L,dtype=t.bool).triu(1),float('-inf')).reshape(-1,M,L)
 sv=vs.float().reshape(-1,L,64)
 return q,k.float(),v.float(),su,sv
def att(score,v,su,sv):
 p=t.cat([score,su],-1).softmax(-1)
 return p[:,:,:P]@v+p[:,:,P:]@sv
def dense(q,k,v,su,sv):
 return att((q@k.transpose(-1,-2))/8,v,su,sv)
