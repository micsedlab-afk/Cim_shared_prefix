"""Recompute paired transfer effects, controls, score counts and conditional area thresholds."""
from analyze import read,write
from pathlib import Path
import numpy as np,csv,json
def controls():
 grid=read('range_grid');orig=read('loss')
 assert len(grid)==len(orig)==41*96
 base={(int(x['group']),int(x['range_id'])):float(x['loss'])for x in orig if x['mask']=='0'}
 diffs=[];picked=[];masks=json.load(open('results/choices.json'))
 for g in sorted(map(int,masks)):
  vals=[r for r in grid if int(r['group'])==g]
  assert len(vals)==len({r['fs']for r in vals})==96
  assert [int(r['trial'])for r in vals]==list(range(96))
  diffs.extend(abs(float(vals[i]['mse'])-base[g,i])for i in range(3))
  z=masks[str(g)];r=z['scale'][1]
  sig=int(min((x for x in orig if int(x['group'])==g and int(x['range_id'])==r),key=lambda x:float(x['loss']))['mask'])
  best=min(vals,key=lambda x:float(x['mse']))
  picked.append(dict(group=g,base_fs=vals[0]['fs'],scale_fs=vals[r]['fs'],fine_fs=best['fs'],locked_mask=sig,sign_mask=z['sign'][0],joint_mask=z['joint'][0],joint_fs=vals[z['joint'][1]]['fs']))
 print('Matched three-range calibration, largest absolute MSE difference',max(diffs))
 write('policies',picked)
 raw=read('sensitivity');assert len(raw)==32*3*41
 local=read('mechanism')
 assert len(local)==656
 denom=sum(int(r['total'])for r in local)
 assert denom==81920*16*7
 for i in local:assert int(i['ideal_max'])<=2 and int(i['max_delta'])<=30
 out=[];per=[];decompose=[]
 for tag in ['new','prior']:
  for offset in [0,-4.2,4.2]:
   rr=[x for x in raw if x['panel']==tag and float(x['mV'])==offset]
   n=sorted({i['window'] for i in rr})
   assert len(n)==16 and len({(i['window'],i['group']) for i in rr})==len(rr)==656
   key={(r['window'],int(r['group'])):r for r in rr}
   if tag=='new' and offset==0:
    for old in local:
     for field in ('base','sign','scale','joint'):assert old[field]==key[old['window'],int(old['group'])][field]
   rng=np.random.default_rng(22741)
   idx=np.c_[rng.integers(8,size=(50000,8)),8+rng.integers(8,size=(50000,8))]
   def matrix(name):return np.array([[float(key[u,g][name]) for g in sorted(map(int,masks))] for u in n])
   fields=['base','sign','scale','joint','fine','locked','without']
   metrics={k:matrix(k) for k in fields}
   for ix,u in enumerate(n):per.append(dict(panel=tag,mV=offset,window=u,**{k:float(v[ix].mean())for k,v in metrics.items()}))
   for left,right in [('joint','scale'),('joint','fine'),('sign','base'),('locked','scale'),('joint','without'),('joint','base'),('fine','scale'),('locked','fine')]:
    a=metrics[left].mean(1);b=metrics[right].mean(1);d=a-b
    lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
    group=(metrics[left]-metrics[right]).mean(0)
    out.append(dict(panel=tag,mV=offset,left=left,right=right,mse=a.mean(),reference=b.mean(),reduction=100*(1-a.mean()/b.mean()),wins=int(sum(d<0)),groups=int(sum(group<0)),lo=lo,hi=hi,worst_drop_group=max((group.sum()-group)/40),firstbook=d[:8].mean(),secondbook=d[8:].mean()))
    for gid,delta in zip(sorted(map(int,masks)),group):
     decompose.append(dict(panel=tag,mV=offset,left=left,right=right,group=gid,delta=delta))
 write('transfer',out);write('transfer_passages',per);write('groups',decompose)
 # Update only the lane term in the historical projection.
 base=next(x for x in csv.DictReader(open('previous/results/area.csv'))if x['util']=='0.35'and x['variant']=='select')
 cells=float(base['scaled_cells_mm2'])-2048*.0001919457
 mm=float(base['macros_mm2'])
 vals=[]
 for x in csv.DictReader(open('hardware/results/physical.csv')):
  if x['corner']!='TT' or x['period']!='1000' or x['top'] not in ['direct','paired','signeddot','corrected']:continue
  for k in ('mapped_um2','post_um2','with_taps'):
   a=float(x[k]);q=cells+.002048*a
   for u in [.30,.35,.375,.40,.45,.50]:
    vals.append(dict(flow=x['flow'],top=x['top'],cost=k,area=a,util=u,projected=mm+.5+q/u,limit=((16-mm-.5)*u-cells)/.002048,min_util=q/(16-mm-.5)))
 write('area',vals)
 print('PASS 96-trial range control, matched diagnostics and layer projection')
if __name__=='__main__':controls()
