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
# Check the linked placement and mechanism records, including the paired counterfactual.
mech=rows('results/mechanism')
for i in mech:
 n=int(i['total'])
 assert 0<=int(i['nominal_only_gt2'])<=int(i['clipped_gt2'])<=int(i['beyond2'])<=int(i['changed'])<=n
 assert int(i['clipped_gt2'])<=int(i['clipped'])<=n and int(i['peak'])<=240
 assert int(i['beyond2'])-int(i['nominal_only_gt2'])<=int(i['unbounded_gt2'])
ab=rows('results/ablation')
for i in ab:
 n=int(i['total'])
 assert 0<=int(i['erased'])<=int(i['nonzero'])<=n and int(i['opposite'])+int(i['erased'])<=int(i['nonzero'])
 assert 0<=int(i['saturated'])<=n and int(i['max_delta'])<=30
for label in ['extra','factor']:
 q=rows('results/'+label+'_diag')
 assert len(q)==16*6*41 and max(int(i['batch_max'])for i in q)<=240
 assert not sum(int(i['clip'])+int(i['coeff'])for i in q)
for a in rows('results/split_means'):
 if a['arm']=='aligned':continue
 b=next(i for i in rows('results/control_means')if i['panel']==a['panel']and i['arm']==a['arm'])
 assert abs(float(a['mse'])-float(b['mse']))<1e-7
print('PASS paired counterfactual counts, matched arms and error decomposition')
