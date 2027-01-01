"""Small instances for the exact decision problem and the shared-mask gap."""
import numpy as np
from pathlib import Path
import itertools,json
def check():
 curve=np.interp(np.arange(241),np.arange(0,241,16),np.array(json.load(open('response.json'))['plane_mV'])/(670./192.))
 assert curve[0]==0 and (np.diff(curve)>0).all()
 def code(n,F):return int(float(np.float32(7*curve[7*n]))*(15./F)+.5)
 assert [code(j,144.3)for j in range(5)]==[0,5,9,14,20]
 def safe(n,F):return code(n,F)<=15
 def feasible(n,F):return [k for k in range(n+1) if safe(k,F)and safe(n-k,F)]
 assert feasible(4,144.3)==[1,2,3] and feasible(7,144.3)==[]
 assert feasible(4,96)==[2]
 # For both dots K=Q. Their sign patterns differ at coordinate 0.
 mask=list(itertools.product([-1,1],repeat=4))
 def passing(x):return {s for s in mask if sum(i*j>0 for i,j in zip(s,x))in feasible(4,96)}
 r=passing([1,1,1,1]);v=passing([-1,1,1,1])
 assert len(r)==len(v)==6 and not r&v
 print('two individually safe dots, shared minimum',min(int(s not in r)+int(s not in v)for s in mask))
if __name__=='__main__':check()
