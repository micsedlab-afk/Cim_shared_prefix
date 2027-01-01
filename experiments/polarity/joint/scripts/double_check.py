"""Independent audit. Does not import a model, optimizer, or primary analysis routine."""
import csv,math,numpy as np,sys,itertools,statistics
from pathlib import Path
from collections import defaultdict, Counter
D=Path('joint/results');C=Path('joint/build')
def get(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def close(x,y):
 assert math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12),(x,y)
def words(z):return ''.join('01'[int(i<0)]for i in z*z[0])
def calibration(tag,n):
 raw=np.load(C/(tag+'_cal.npz'),allow_pickle=False)
 a={(int(r['group']),r['kind']):r for r in get(tag+'_masks')}
 b={(int(r['group']),r['kind']):r for r in get(tag+'_min')}
 c={(int(r['group']),r['arm']):r for r in get(tag+'_policy')}
 gs=sorted(set(k[0]for k in a));assert len(gs)==n and len(a)==len(b)==n*5 and len(c)==n*6
 order=['orig','balance','weighted','random','random2']
 old={int(x['group']):x['mask']for x in csv.DictReader(open('balance/results/'+tag+'_mask.csv'))if x['policy']=='balance'}
 for g in gs:
  gram=raw[str(g)];loss=raw['L'+str(g)]
  assert loss.shape==(5,24,10) and np.isfinite(loss).all()
  assert np.linalg.norm(gram-gram.T)/np.linalg.norm(gram)<1e-12
  m=gram-np.diag(np.diag(gram));seed=np.random.default_rng(93001+g).choice([-1.,1.],size=(32,64));seed[0]=1
  def solve(s):
   x=s.copy()
   for _ in range(2048):
    marginal=-4*x*(m@x)
    j=int(np.argmin(marginal))
    if marginal[j]>=0:return x
    x[j]*=-1
   raise RuntimeError(g)
  win=min(map(solve,seed),key=lambda x:x@gram@x)
  w=['0'*64,old[g],words(win),words(seed[1]),words(seed[2])]
  for j,kind in enumerate(order):
   assert a[g,kind]['word']==w[j]
   i,k=min(itertools.product(range(24),range(10)),key=lambda xy:loss[j,xy[0],xy[1]])
   z=b[g,kind];close(z['loss'],loss[j,i,k]);close(z['fs'],raw['F'][i]);close(z['gain'],raw['gain'][k])
  for arm,idx in dict(base=[0],fixed=[1],retuned=[1],pair=[0,1],joint=[0,1,2],random=[0,3,4]).items():
   j=min(idx,key=lambda j:loss[j].min());z=c[g,arm];assert z['word']==w[j] and z['kind']==order[j]
   f,k=np.unravel_index(np.argmin(loss[0 if arm=='fixed'else j]),(24,10))
   close(z['loss'],loss[j,f,k]);close(z['fs'],raw['F'][f]);close(z['gain'],raw['gain'][k])
 print(tag,'independent search',loss.size*n,'grid entries,',32*n,'start points PASS')
def arithmetic(tag,n):
 cross=get(tag+'_transitions')
 assert len(cross)==8*n
 sums={x['event']:x for x in get('paired') if x['model']==tag}
 assert set(sums)=={'added','removed','clear','common'}
 for event,row in sums.items():
  close(row['count'],sum(int(x[event]) for x in cross))
  close(row['mean_mass'],statistics.fmean(float(x[event+'_mass']) for x in cross))
 for arm,y in [('base','removed'),('fixed','added')]:
  data=[x for x in get(tag+'_local') if x['arm']==arm]
  assert sum(int(x['clips']) for x in data)==int(sums[y]['count'])+int(sums['common']['count'])
  close(statistics.fmean(float(x['mass']) for x in data), float(sums[y]['mean_mass'])+float(sums['common']['mean_mass']))
 print(tag,'paired ADC accounting PASS')
 table=[r for r in get('factorial') if r['model']==tag]
 raw=get(tag+'_factorial')
 assert len(table)==4 and len(raw)==32*n
 for r in table:
  sub=[y for y in raw if (y['mask'],y['scale'])==(r['mask'],r['scale'])]
  assert len({(y['window'],y['group']) for y in sub})==len(sub)==8*n
  for k,key in [('clip','clips'),('score','score'),('mass','mass'),('mse','mse')]:
   den=sum(int(y['rows']) for y in sub) if k in ('clip','score') else len(sub)
   close(r[k],math.fsum(float(y[key]) for y in sub)/den)
 print(tag,'factorial substitution PASS')
 # Independent aggregation using one dictionary per title, without the primary stats helpers.
 local=defaultdict(list);dec=defaultdict(list)
 for r in get(tag+'_local'):local[r['window'],r['arm']].append(r)
 for r in get(tag+'_targets'):dec[r['window'],r['arm']].append(r)
 pos=sorted(set(k[0] for k in local));assert len(pos)==8
 metrics=defaultdict(list)
 for k in sorted(dec):
  w,u=k;a=local[k];z=dec[k];assert sorted(int(r['position'])for r in z)==list(range(16))
  for col in ['kl','nll','agree','correct']:metrics[u,col].append(statistics.fmean(float(x[col])for x in z))
  if not a:continue
  assert len(a)==n
  for col in ['mass','mse']:metrics[u,col].append(statistics.fmean(float(x[col])for x in a))
  for col,key in [('clip','clips'),('score','score')]:metrics[u,col].append(math.fsum(float(x[key])for x in a)/sum(int(x['rows'])for x in a))
 for r in get('summary'):
  if r['model']==tag:
   for key,val in r.items():
    if key not in ('model','arm')and val!='':close(val,statistics.fmean(metrics[r['arm'],key]))
 samples=np.random.default_rng(4103).choice(8,size=400000).reshape(-1,8)
 for r in get('effects'):
  if r['model']!=tag:continue
  k=r['metric'];d=[y-x for x,y in zip(metrics[r['ref'],k],metrics[r['arm'],k])]
  close(r['diff'],statistics.fmean(d));close(r['lower'],sum(z<0 for z in d))
  close(r['omit1727'],statistics.fmean(z for z,s in zip(d,pos) if '1727_'not in s))
  close(r['p'],sum(abs(math.fsum(z*i for z,i in zip(d,signs)))>=abs(math.fsum(d))-8e-15 for signs in itertools.product([1,-1],repeat=8))/256)
  if k in ['mse','kl','nll','clip','mass','score']:
   res=np.sort(sum(np.take(d,col)for col in samples.T)/8)
   for field,p in [('lo',.025),('hi',.975)]:
    ix=p*(len(res)-1);i=int(ix);close(r[field],res[i]+(ix-i)*(res[i+1]-res[i]))
 for r in get('limits'):
  if r['model']==tag:
   x=[a for a in get(tag+'_bounds') if a['arm']==r['arm']]
   for col in ('rows','low','mid','high','diglow','dighigh'):close(r[col],sum(int(z[col])for z in x))
 for r in get('corners'):
  if r['model']==tag:
   x=[a for a in get(tag+'_offsets') if a['arm']==r['arm']and a['corner']==r['corner']]
   assert len(x)==8
   close(r['mse'],statistics.fmean(float(z['mse'])for z in x));close(r['clip'],statistics.fmean(int(z['clips'])/int(z['rows'])for z in x))
 print(tag,'independent book means, intervals, signs, omission, bounds and stress PASS')
if __name__=='__main__':
 assert __debug__
 for tag,n in [('s',77),('q',41)]:
  calibration(tag,n)
  if '--calibration'not in sys.argv:arithmetic(tag,n)
 old=get('llama_sample_arm')
 for r in get('historical'):
  a,b=r['contrast'].split('-')
  def avg(u):return statistics.fmean(math.log(float(x['ppl_window']))for x in old if x['arm']==u and x['Lp']==r['prefix'])
  delta=avg(a)-avg(b);close(r['delta_nll'],delta);close(r['ppl_pct'],100*(math.exp(delta)-1))
 print('archive reconstructed from perplexities PASS')
