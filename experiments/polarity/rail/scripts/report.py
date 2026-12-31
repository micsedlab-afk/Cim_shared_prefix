"""Audit per-token records and rebuild all paired summaries with NumPy alone."""
from pathlib import Path
import numpy as np,json,csv,hashlib
D=Path('rail/results')
def read(k):return list(csv.DictReader((D/(k+'.csv')).open()))
def write(k,r):
 with (D/(k+'.csv')).open('w')as f:
  s=csv.DictWriter(f,fieldnames=r[0]);s.writeheader();s.writerows(r)
rng=np.random.default_rng(22741)
idx=np.c_[rng.integers(8,size=(50000,8)),8+rng.integers(8,size=(50000,8))]
def stats(x,y):
 assert x.shape==y.shape==(16,) and np.isfinite(x+y).all()
 z=x-y
 lo,hi=np.quantile(z[idx].mean(1),[.025,.975])
 return dict(leftmean=x.mean(),rightmean=y.mean(),delta=z.mean(),lo=lo,hi=hi,wins=int(sum(z<0)),Darwin=z[:8].mean(),Doyle=z[8:].mean(),minloo=(z.sum()-z.max())/15,maxloo=(z.sum()-z.min())/15)
def win(tag):return [f'{b}_{i:02d}' for b in [1228,1661] for i in range(1 if tag=='odd'else 2,17,2)]
def checkpol():
 base=read('search');pol=read('policy')
 assert len(base)==len({(r['group'],r['fs'],r['b'],r['gain']) for r in base})==41*432
 assert len(pol)==41*4
 for r in pol:
  key='endpoint' if r['arm'] in ('endpoint','edense') else 'uniform'
  col='dense'if r['arm'].endswith('dense')else'digital'
  sub=[i for i in base if i['group']==r['group'] and int(i[key])]
  assert len(sub)==240
  w=min(sub,key=lambda i:float(i[col]))
  assert w[col]==r['loss']and all(w[k]==r[k]for k in ('fs','gain','b'))
 assert max(int(i['peak'])for i in base)<=240
 print('PASS 41 groups, 240 choices per arm, 48 shared')
def fold(rows,names,keys,num,token=False):
 arms=sorted({r['arm']for r in rows})
 assert len(rows)==len({(r['window'],r['position'if token else'group'],r['arm'])for r in rows})==len(names)*num*len(arms)
 a={}
 for s in arms:
  for field in keys:
   if s=='dense' and field=='kld':continue
   v=np.array([[float(r[field])for r in rows if r['window']==w and r['arm']==s]for w in names])
   assert v.shape==(16,num) and np.isfinite(v).all()
   a[s,field]=v.mean(1)
 return a
def main():
 checkpol()
 names0=json.load(open('results/test.json'));names1=json.load(open(D/'heldout.json'))
 assert sorted(i['window']for i in names1)==win('odd') and sorted(i['window']for i in names0)==win('even')
 assert len({i['sha256']for i in names1+names0})==32
 summary=[];pairs=[];windows=[];mom=[];checks=[]
 def summarize(kind,tag,off,a,tests):
  for (k,name),x in a.items():
   summary.append(dict(stage=kind,panel=tag,mV=off,arm=k,metric=name,mean=x.mean(),Darwin=x[:8].mean(),Doyle=x[8:].mean()))
   for w,y in zip(win(tag),x):windows.append(dict(stage=kind,panel=tag,mV=off,arm=k,metric=name,window=w,value=y))
  for l,r in tests:
   for arm,name in a:
    if arm==l and (r,name)in a:
     pairs.append(dict(stage=kind,panel=tag,mV=off,left=l,right=r,metric=name,**stats(a[l,name],a[r,name])))
 for tag in ['odd','even']:
  names=win(tag);tt=read(tag+'_targets');dd=read(tag+'_diag');local=read(tag+'_local')
  assert len(tt)==16*16*8 and len(dd)==16*7*41 and len(local)==16*41*9*3
  assert max(int(i['peak_batch'])for i in dd)<=240 and max(int(i['peak'])for i in local)<=240
  assert all(not int(i['coeff']) and not int(i['clip'])for i in dd)
  if tag=='even':
   old={(i['window'],i['position'],i['arm']):i for i in csv.DictReader(open('results/factor_targets.csv'))}
   for k,h in [('dense','dense'),('old','rotate'),('rdigital','rdigital')]:
    rr=[i for i in tt if i['arm']==k]
    for metric in ('kl','nll','agree','correct'):
     d=[float(i[metric])-float(old[i['window'],i['position'],h][metric])for i in rr]
     checks.append(dict(arm=k,metric=metric,mean=np.mean(d),max_abs=max(map(abs,d))))
  tests=[('endpoint','uniform'),('endpoint','removed'),('uniform','old'),('endpoint','old'),('edense','udense'),('edense','endpoint'),('udense','uniform')]
  aa=fold(tt,names,['kl','kld','nll','agree','correct'],16,True)
  assert not aa['dense','kl'].any() and not aa['rdigital','kld'].any()
  summarize('decoder',tag,0,aa,tests+[(s,'rdigital')for s in ('uniform','endpoint','old','edense','udense')])
  for change in ['0','-4.2','4.2']:
   a=fold([i for i in local if i['mV']==change],names,['conversion','dense'],41)
   summarize('local',tag,change,a,tests+[('uniform','range'),('uniform','nogain'),('uniform','nested'),('endpoint','nested')])
   if change=='0':primary=a
  proxy=fold([i for i in read('proxy_transfer') if i['panel']==tag],names,['conversion','dense'],41)
  for k in ('uniform','endpoint'):
   for field in ('conversion','dense'):assert np.allclose(primary[k,field],proxy[k,field],atol=2e-8,rtol=0)
  summarize('proxy',tag,0,proxy,[('jac_plain','raw_plain'),('jac_flex','raw_flex'),('jac_plain','uniform'),('jac_flex','endpoint'),('jac_flex','jac_plain'),('jac_flex','uniform')])
  screen=fold([i for i in read('screen_transfer') if i['panel']==tag],names,['conversion','dense'],41)
  tests=[]
  for k in ('uniform','endpoint'):
   for field in ('conversion','dense'):assert np.allclose(primary[k,field],screen[k,field],atol=2e-8,rtol=0)
   tests.extend([(k+'_jac',k),(k+'_raw',k),(k+'_spread',k),(k+'_jac',k+'_spread'),(k+'_jac',k+'_raw')])
  summarize('screen',tag,0,screen,tests)
  mm=read(tag+'_moments')
  assert len(mm)==656
  assert sum(int(i['count'])for i in mm)==18350080
  for i in mm:
   b=int(i['b'])
   assert abs(float(i['after'])-float(i['before'])-b*b*float(i['A'])+2*b*float(i['B']))<1e-8
  for g in sorted({int(i['group'])for i in mm}):
   r=[i for i in mm if int(i['group'])==g];assert len(r)==16
   sums={k:sum(float(i[k])for i in r)for k in ['count','rail','saturated','imbalance','moved','before','after','A','B']}
   mom.append(dict(panel=tag,group=g,b=r[0]['b'],**sums,bopt=sums['B']/sums['A']if sums['A']else 0))
  print('PASS',tag,'peak',max(int(i['peak_batch']) for i in dd),'shift',max(int(i['maxshift']) for i in dd))
 write('means',summary);write('pairs',pairs);write('passages',windows);write('by_group',mom);write('previous_check',checks)
 for r in pairs:
  if r['left']=='endpoint' and r['right']=='uniform' and r['metric']in ('conversion','kl','kld')and str(r['mV'])=='0':print(r['panel'],r['metric'],r['delta'],r['lo'],r['hi'])
if __name__=='__main__':main()
