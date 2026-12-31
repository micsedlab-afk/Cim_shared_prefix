from pathlib import Path
import numpy as np,csv,hashlib,json
assert __debug__
def rows(f):return list(csv.DictReader(open(f+'.csv')))
resp=json.load(open('response.json'))
for suf,k in [('nominal_points.csv','csv'),('digitization_provenance.json','provenance')]:
 assert hashlib.sha256(Path('raw_fig16_'+suf).read_bytes()).hexdigest()==resp['fig16_'+k+'_sha256']
mask=json.load(open('results/choices.json'))
assert set(map(int,mask))==set(range(48))-{0,1,3,4,5,7,16}
a=np.full((48,32,3),np.nan)
for i in rows('results/loss'):a[int(i['group']),int(i['mask']),int(i['range_id'])]=float(i['loss'])
for g,s in mask.items():
 b=a[int(g)]
 assert np.isfinite(b).all()
 assert s['sign']==[b[:,0].argmin(),0] and s['scale']==[0,b[0].argmin()] and tuple(s['joint'])==np.unravel_index(b.argmin(),b.shape)
d=rows('results/diag');assert max(int(i['batch_max'])for i in d)<=240
assert {i['window']for i in d}=={i['window'] for i in json.load(open('results/test.json'))}
r=rows('hardware/results/physical');assert len(r)==30
for i in r:
 assert not int(i['drc']) and not int(i['unmatched'])
 if i['flow']=='slow':
  assert not int(i['electrical']) and float(i['hold'])>=0
  if i['period']=='1600' or i['corner']!='SS':assert float(i['setup'])>=0
assert Path('hardware/results/check.txt').read_text().startswith('PASS tiles=8192 terms=8388608')
t=Path('hardware/results/trace.txt').read_text()
for i in [0,1]:assert f'PASS mode={i} tile_columns=10496 terms=10747904' in t
print('PASS choices, digitization, 30 STA checks, simulation receipts')
