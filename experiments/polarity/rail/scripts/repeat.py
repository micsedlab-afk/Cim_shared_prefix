"""Recompute the four overlapping-check Darwin inputs with the alternate prefill thread setting."""
from decode import *
import lowmem
def run():
 rr=[];delta=[];pol=policies();fixed=frozen();begin=time.time()
 rer=CACHE/'threadcheck';rer.mkdir(exist_ok=True,parents=True)
 lowmem.C=rer
 for n,s in holdout():
  if not n.startswith('1228') or int(n[-2:])>7:continue
  nt=1 if n=='1228_07' else 3
  t.set_num_threads(nt)
  if not (rer/(n+'.pt')).exists():lowmem.stream(n,s)
  aa=t.load(C/(n+'.pt'),weights_only=True);bb=t.load(rer/(n+'.pt'),weights_only=True)
  assert t.equal(s,aa[0])and t.equal(s,bb[0])
  for key,a,b in zip(['k','v'],aa[1:],bb[1:]):
   d=(a.float()-b.float()).abs()
   delta.append(dict(window=n,alternative_threads=nt,tensor=key,different=int((d>0).sum()),elements=d.numel(),max=float(d.max()),mean=float(d.mean())))
  t.set_num_threads(1)
  test.__globals__['C']=rer
  # The trace names use a separate directory for this alternative run.
  old_cache=test.__globals__['CACHE']
  test.__globals__['CACHE']=rer
  out,diag=test(n,s,pol,fixed)
  assert not sum(int(i['clip'])+int(i['coeff'])for i in diag)
  test.__globals__['C']=C;test.__globals__['CACHE']=old_cache
  rr+=out;write('threads_targets',rr);write('threads_cache',delta)
  print(n,nt,time.time()-begin,flush=True)
if __name__=='__main__':run()
