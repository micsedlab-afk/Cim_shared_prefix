"""Reconstruct constrained screening *only* from calibration data. Use 24 finalists per group."""
from pathlib import Path
import numpy as np
from report import read,write
def build():
 gm={(int(i['group']),i['method'],float(i['fs'])):np.array([float(i[k])for k in ('aa','ab','bb','ac','bc','cc')])for i in read('moments_fit')}
 def estimate(r,mode):
  g=int(r['group']);f=float(r['fs']);b=int(r['b']);s=float(r['gain'])
  a,h,j,k,m,z=gm[g,mode,f]
  return s*s*(a+2*b*h+b*b*j)-2*s*(k+b*m)+z
 rr=[];table=read('search')
 for g in sorted({int(r['group']) for r in table}):
  for arm in ['uniform','endpoint']:
   grid=[i for i in table if int(i['group'])==g and int(i[arm])]
   best=min(float(i['digital'])for i in grid)
   losses=np.array([float(i['digital']) for i in grid])
   assert len(grid)==240
   for mode in ('raw','jac','spread','random'):
    if mode=='random':
     # Exact expectation of the minimum of 24 uniformly sampled candidates without replacement.
     from math import comb
     weights=np.array([comb(239-i,23)/comb(240,24) for i in range(217)])
     assert abs(weights.sum()-1)<1.e-10
     val=float(weights@np.sort(losses)[:217]);r=None;hit=.1
    else:
     if mode=='spread':
      # One uniform gain at all 24 ranges. Two treatments at all 12 ranges for the endpoint policy.
      shortlist=[i for i in grid if float(i['gain'])==1.06 and int(i['b'])in (0,1)]
     else:shortlist=sorted(grid,key=lambda r:estimate(r,mode))[:24]
     assert len(shortlist)==24
     r=min(shortlist,key=lambda i:float(i['digital']));val=float(r['digital']);hit=int(best==val)
    rr.append(dict(group=g,arm=arm,method=mode,fs=r['fs'] if r else '',gain=r['gain']if r else '',b=r['b']if r else '',minimum=best,selected=val,hit=hit))
 write('screen',rr)
 for a in ('uniform','endpoint'):
  for m in ['jac','raw','spread','random']:
   z=[r for r in rr if r['arm']==a and r['method']==m]
   print(a,m,round(100*(sum(x['selected']for x in z)/sum(x['minimum']for x in z)-1),3),sum(x['hit']for x in z))
if __name__=='__main__':build()
