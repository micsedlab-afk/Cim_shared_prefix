"""Prepare the previous eight fit windows and sixteen even test windows."""
from fit_endpoint import *
if __name__=='__main__':
 load()
 for n,s in list(calibrate())+list(panel()):
  if not (C/(n+'.pt')).exists():prep(n,s)
  assert t.equal(t.load(C/(n+'.pt'),weights_only=True)[0],s)
  print(n,flush=True)
