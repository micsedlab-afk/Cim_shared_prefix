import numpy as np
from pathlib import Path
import hashlib
src=Path('../build')
dest=Path('build/trace.bin')
count=0
with dest.open('wb') as f:
 for b in [1661,1228]:
  files=sorted(src.glob(f'trace_{b}_02_*.npz'))
  assert len(files)==41
  for fn in files:
   z=np.load(fn)
   for i in [0,1]:
    e=z['ex'].reshape(2,1024)[i]
    v=z['v'].reshape(2,1024,64)[i]
    den=z['den'].ravel()[i]
    num=z['num'].reshape(2,64)[i]
    # Independent integer reconstruction.
    w=np.pad(e.astype('i8'),(0,2)).reshape(171,6)
    s=(w.max(1,keepdims=True)>(496<<np.arange(8))).sum(1,keepdims=True)
    wt=(((w+(8<<s))>>(4+s))<<s).ravel()[:1024]
    assert wt.sum()==den and np.array_equal(wt@v,num)
    for col in range(64):
     np.pad(e,(0,2)).astype('<u2').tofile(f)
     np.pad(v[:,col],(0,2)).astype('i1').tofile(f)
     np.array([den,num[col]],dtype='<i8').tofile(f)
     count+=1
print(count,'tile columns',hashlib.sha256(dest.read_bytes()).hexdigest())
