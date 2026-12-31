"""Finite checks for the split conversion bound and integer value correction."""
import numpy as np
from pathlib import Path
import json
# Enumerate positive two-way partitions in 1/32 LSB up to 30. Include all ties.
t=np.arange(961)
b=np.maximum(t[:,None]-t[None,:],0)
s=(b+16)//32+((t+16)//32)[None,:]
valid=t[None,:]<=t[:,None]
def width(x):return np.where(valid,x,-1).max(1)-np.where(valid,x,9999).min(1)
w=width(s)
clip=width(np.minimum(15,(b+16)//32)+np.minimum(15,(t+16)//32)[None,:])
assert w.max()==1 and clip.max()==15
assert (clip<=np.minimum(15,np.maximum(1,t//32+1-15))).all()
# Extremal construction with legal signed Q4 and K4, ideal full scale 15.
a=np.array([5,5,5,5]);k=np.array([3,3,-3,-3])
def four(mask):
 x=a*mask;y=k*mask
 pos=lambda x:np.maximum(x,0)
 def dot(i,j):return int(min(15,pos(x*i)@pos(y*j)))
 vals=[dot(i,j) for i in [1,-1] for j in [1,-1]]
 return vals,vals[0]-vals[1]-vals[2]+vals[3]
left=four(np.array([1,1,1,-1]));right=four(np.array([1,-1,1,1]))
assert a@k==0 and right[1]-left[1]==30
# Repeat using all actual scales, nominal curve and legal products.
curve=np.array(json.load(open('response.json'))['plane_mV'])/(670/192)
ex=[]
for f in [24,32,48,64,81.2,108,144.3,224]:
 # Each nonzero q is 1, each k is +/-7, four groups of n terms.
 # Also sweep repeated q=1..7 and K=1..7, 4n <=64.
 best=(-1,None)
 for q in range(1,8):
  for k0 in range(1,8):
   for n in range(1,16):
    def c(u):
     z=k0*np.interp(u,np.arange(0,241,16),curve)
     return min(15,int(z*(15/f)+.5))
    delta=2*abs(2*c(n*q)-c(2*n*q))
    if delta>best[0]:best=(delta,[q,k0,n,c(n*q),c(2*n*q)])
 ex.append((f,*best))
assert max(e[1] for e in ex)==30
# Equality on each elementary signed product and exponent, including -128.
v=np.arange(-128,128)[:,None,None]
wt=np.arange(32)[None,:,None]<<np.arange(8)[None,None,:]
assert np.array_equal(v*wt,(v+128)*wt-(wt<<7))
assert 1024*31*128 < 2**22 and 1024*31*128*255<2**30
assert 1024*31*128*128 < 2**29
print('PASS 462241 quantizer partitions, 65536 signed factors, nominal examples',ex)
# Nominal response lies between alpha*x and beta*x. Ratios extend through
# linear interpolation, nonnegative bit-plane additions and common ADC gain.
ratios=curve[1:]/np.arange(16,241,16)
rho=ratios.max()/ratios.min()
for high in range(16,31):
 # low is either already saturated in one quadrant or bounded below
 # by (high - 1)/rho - 1, using two half-code rounding errors.
 assert min(15,np.ceil((high-1)/rho-1))>=high-15
for fs,delta,(q,k0,n,_,_) in ex:
 a=np.zeros(64,dtype=int);k=a.copy()
 a[:4*n]=q;k[:2*n]=k0;k[2*n:4*n]=-k0
 a[-1]=7;k[-2]=7
 assert a@k==0 and max(abs(a))==max(abs(k))==7
 def nominal(flip):
  x=a*flip;y=k*flip
  def adc(i,j):
   cnt=np.maximum(i*x,0)@((np.maximum(j*y,0)[:,None]>>np.arange(3))&1)
   assert max(cnt)<=240
   u=np.float32(np.interp(cnt,np.arange(0,241,16),curve)@np.array([1,2,4]))
   return min(15,int(float(u)*(15/fs)+.5))
  return adc(1,1)-adc(1,-1)-adc(-1,1)+adc(-1,-1)
 f=np.ones(64,dtype=int);g=f.copy()
 f[3*n:4*n]=-1;g[n:2*n]=-1
 assert nominal(g)-nominal(f)==delta
print('PASS 8 attained bounds with scale-setting lanes, gain ratio',rho)
