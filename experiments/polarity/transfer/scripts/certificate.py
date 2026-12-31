"""Audit the calibration lower bounds with NumPy. --raw replays every pruning decision."""
from statistics_report import read,write,old,R
from pathlib import Path
import numpy as np,json,sys
def replay(bank,anchor,sort):
 assert bank.shape==(240,112) and np.isfinite(bank).all() and (bank>=0).all()
 visited=np.zeros_like(bank,dtype=bool);visited[anchor]=True
 v=bank.sum(1)
 best=min(anchor,key=v.__getitem__)
 order=np.argsort(-bank[best],kind='stable') if sort else np.arange(112)
 active=np.setdiff1d(np.arange(240),anchor)
 work=len(anchor)*112;last=0
 for stop in (2,6,14,30,54,82,112):
  visited[np.ix_(active,order[last:stop])]=True
  work+=((len(active)+15)//16)*16*(stop-last)
  subtotal=np.where(visited,bank,0).sum(axis=1)
  active=active[subtotal[active]<=v[best]]
  last=stop
 assert subtotal.argmin()==v.argmin()
 return visited,work
def audit(raw=False):
 bench=read('timing');summ=read('comparison');certs=read('bounds')
 base=read('search',old)
 grid=sorted(set((float(r['fs']),float(r['gain']))for r in base if r['uniform']=='1'))
 assert len(grid)==240
 prior={(int(r['group']),grid.index((float(r['fs']),float(r['gain'])))):float(r['digital'])for r in base if r['uniform']=='1'}
 assert len(prior)==9840
 anchors=[grid.index((f,s))for f in (156,187.65,200,224)for s in (.98,1.02,1.06,1.10)]
 methods=['full','natural','sorted']
 assert len(bench)==len({(r['group'],r['method'],r['rep'])for r in bench})==369
 assert len(certs)==9840 and len(summ)==len(set(r['group']for r in summ))==41
 matching=0
 for summary in summ:
  g=int(summary['group']);comp=[r for r in certs if int(r['g'])==g]
  assert [int(r['id']) for r in comp]==list(range(240))
  full=np.array([float(r['full'])for r in comp])
  lower=np.array([float(r['bound'])for r in comp])
  count=np.array([int(r['count'])for r in comp]);keep=(count==112)
  natural=np.array([int(r['natural'])for r in comp])
  assert np.all((0<=lower)&(lower<=full)) and np.all(count[anchors]==112)
  pivot=min(anchors,key=full.__getitem__)
  assert pivot==int(summary['pilot'])
  assert np.all(lower[~keep]>full[pivot]) and np.all(lower[keep]==full[keep])
  assert keep[full.argmin()] and lower.argmin()==full.argmin()==int(summary['argmin'])
  assert float(summary['visited_max_difference'])==0
  legacy=np.array([prior[g,i]for i in range(240)])
  assert np.max(abs(legacy-full))==float(summary['max_mse_change'])
  assert legacy.argmin()==int(summary['legacy_argmin'])
  matching+=int(legacy.argmin()==full.argmin())
  for m in methods:
   trials=[r for r in bench if int(r['group'])==g and r['method']==m]
   assert len(trials)==3 and sorted(r['position']for r in trials)==['0','1','2']
   c={'sorted':count,'natural':natural,'full':np.full(240,112)}[m]
   for r in trials:
    assert float(r['mse'])==full.min() and int(r['winner'])==full.argmin()
    assert grid[full.argmin()]==(float(r['fs']),float(r['gain']))
    assert int(r['logical'])==c.sum() and int(r['complete'])==sum(c==112)
    assert int(r['executed'])>=c.sum() and float(r['cpu'])>0 and float(r['wall'])>0
   if raw and m!='full':
    with np.load(Path('transfer/build')/f'p{g}.npz',allow_pickle=False)as data:
     bank=data['bank'];assert np.array_equal(bank.mean(1),full)
     mask,work=replay(bank,anchors,m=='sorted')
     assert np.array_equal(mask,data[m])and np.array_equal(mask.sum(1),c)
     assert all(int(r['executed'])==work for r in trials)
     if m=='sorted':assert np.array_equal(np.where(mask,bank,0).mean(1),lower)
 legacy_rows=read('legacy')
 assert len(legacy_rows)==len({(r['group'],r['method'])for r in legacy_rows})==123
 assignments={(r['group'],r['arm']):(float(r['fs']),float(r['gain'])) for r in read('assignments')}
 for r in legacy_rows:
  key='m7'if r['method']=='projection'else'm0'
  assert (float(r['fs']),float(r['gain']))==assignments[r['group'],key] and r['match']=='1'
 samples=read('sensitivity')
 assert len(samples)==len({(r['group'],r['trial'])for r in samples})==41*64
 assert all(0<int(r[k])<=26880 for r in samples for k in ('random_order','random_pilot'))
 outcome=[]
 for k in ['cpu','wall']:
  def times(method):
   return np.array([[float(r[k])for r in bench if r['group']==s['group'] and r['method']==method] for s in summ])
  reference=times('full')
  for m in methods:
   z=[r for r in bench if r['method']==m and r['rep']=='0'];v=times(m)
   assert v.shape==(41,3)
   outcome.append(dict(metric=k,method=m,logical=sum(int(r['logical'])for r in z),executed=sum(int(r['executed'])for r in z),complete=sum(int(r['complete'])for r in z),seconds=v.sum()/3,ratio=reference.sum()/v.sum(),median_group_ratio=np.median(reference.sum(1)/v.sum(1)),groups_faster=int(sum(reference.sum(1)>v.sum(1))),rep0=reference[:,0].sum()/v[:,0].sum(),rep1=reference[:,1].sum()/v[:,1].sum(),rep2=reference[:,2].sum()/v[:,2].sum()))
 write('cost',outcome)
 print('PASS 9840 bounds, 41 groups, 369 trials, earlier winners matched',matching,'raw replay',raw)
if __name__=='__main__':audit('--raw'in sys.argv)
