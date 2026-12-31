"""Rebuild the factorial comparisons and paired tests using Python and NumPy."""
import csv,json,itertools
from pathlib import Path
import numpy as np
R=Path('transfer/results');old=Path('rail/results')
assert __debug__
def read(name,root=R):return list(csv.DictReader((root/(name+'.csv')).open()))
def write(name,rows):
 with open(R/(name+'.csv'),'w')as f:
  s=csv.DictWriter(f,fieldnames=rows[0]);s.writeheader();s.writerows(rows)
books=['84','98','1260','345','76','205','1232','3207']
test=['x'+b+'_'+s for b in books for s in ('03','06')]
dev=[str(b)+'_%02d'%j for b in [1661,1228] for j in range(1,17,2)]
arms=['dense','rdigital']+['m'+str(i) for i in range(8)]+['fixed','endpoint','removed']
metrics=['kl','nll','kld','agree','correct']
draws=np.random.default_rng(31291).integers(8,size=(50000,8))
sign=np.asarray(list(itertools.product([-1,1],repeat=8)))
def average(x):
 x=np.asarray(x);assert x.shape==(16,) and np.isfinite(x).all()
 return x.reshape(8,2).mean(axis=1)
def interval(z):
 assert z.shape==(8,)
 lo,hi=np.quantile(z[draws].mean(1),[.025,.975])
 vals=(sign*z).mean(1);loo=(z.sum()-z)/7
 return dict(delta=z.mean(),lo=lo,hi=hi,minloo=loo.min(),maxloo=loo.max(),positive=int(sum(z>0)),negative=int(sum(z<0)),p=np.mean(abs(vals)>=abs(z.mean())-1.e-15))
def targets(p,win):
 data=read(p+'_targets');values={(r['window'],r['arm'],int(r['position'])):r for r in data}
 assert len(values)==len(data)==len(win)*len(arms)*16
 mm=read(p+'_manifest')
 assert sorted(i['window']for i in mm)==sorted(win)
 assert all(i['prefill']=='3' and i['decoder']=='1'for i in mm)
 diag=read(p+'_diag')
 assert len(diag)==len({(r['window'],r['arm'])for r in diag})==len(win)*(len(arms)-1)
 assert all(int(r['groups'])==41 and int(r['peak_batch'])<=240 and int(r['maxshift'])<=7 for r in diag)
 print(p,'clips',sum(int(r['clip'])for r in diag),'coefficients',sum(int(r['coeff'])for r in diag))
 result={}
 for a,m in itertools.product(arms,metrics):
  if a=='dense' and m=='kld':continue
  mat=np.array([[float(values[w,a,i][m])for i in range(16)]for w in win])
  assert np.isfinite(mat).all() and mat.min()>=-1.e-10
  result[a,m]=mat.mean(1)
 assert np.all(result['dense','kl']==0) and np.all(result['rdigital','kld']==0)
 if p=='dev':
  alt=['1228_01','1228_03','1228_05']
  prev=[r for r in read('odd_targets',old) if r['window']not in alt]+[r for r in read('threads_targets',old) if r['window']in alt]
  oldmap={'dense':'dense','rdigital':'rdigital','uniform':'m0','endpoint':'endpoint','removed':'removed'}
  extra=[r for r in read('short_targets',old)if r['window']not in alt and r['arm']in ('uniform_spread','uniform_jac')]
  oldmap.update(uniform_spread='fixed',uniform_jac='m7')
  n=0
  for r in prev+extra:
   if r['arm']not in oldmap:continue
   q=values[r['window'],oldmap[r['arm']],int(r['position'])]
   assert all(q[m]==r[m]for m in metrics),(q,r)
   n+=1
  assert n==1696
  print('Identical earlier target records',n)
 return result
def assignment():
 a=read('assignments');assert len(a)==41*(len(arms)-1)
 v={(int(r['group']),r['arm']):(float(r['fs']),float(r['gain']),int(r['boost']))for r in a}
 groups=sorted(set(g for g,k in v))
 assert len(groups)==41
 pol={(int(r['group']),r['arm']):(float(r['fs']),float(r['gain']),int(r['b'])) for r in read('policy',old)}
 for r in read('screen',old):
  if r['method']in ('jac','spread') and r['arm']=='uniform':
   pol[int(r['group']),r['method']]=float(r['fs']),float(r['gain']),int(r['b'])
 for g in groups:
  for i in range(8):assert v[g,'m'+str(i)]==pol[g,'jac'if i&(1<<(g//16)) else'uniform']
  assert v[g,'fixed']==pol[g,'spread'] and v[g,'endpoint']==pol[g,'endpoint']
  assert v[g,'removed']==(*pol[g,'endpoint'][:2],0)
 counts=[]
 for j in range(3):
  sub=[g for g in groups if g//16==j]
  counts.append(dict(band=j,groups=len(sub),changed=sum(v[g,'m0']!=v[g,'m7']for g in sub)))
 assert sum(r['changed']for r in counts)==16
 write('counts',counts)
 return groups
def local(groups):
 data=read('local')
 a={(i['window'],int(i['group']),i['arm']):i for i in data}
 assert len(data)==len(a)==16*41*5
 vals={}
 for m in ['conversion','dense']:
  for arm in arms[2:]:
   def use(g):
    if arm not in ('m1','m2','m3','m4','m5','m6'):return arm
    return 'm7'if int(arm[1])&(1<<(g//16))else'm0'
   vals[arm,m]=np.array([[float(a[w,g,use(g)][m])for g in groups]for w in test]).mean(1)
 records=read('scores');assert len(records)==len({(r['window'],r['group'])for r in records})==656
 assert sum(int(r['count'])for r in records)==18350080
 for a,m in [('endpoint','after'),('removed','before')]:
  vals[a,'score']=np.asarray([sum(float(r[m])for r in records if r['window']==w)/(81920*14) for w in test])
 return vals
def attribution(x,metric):
 # Mobius transform followed by exact Shapley values. Verify with all six orders.
 v=np.array([average(x['m'+str(i),metric])for i in range(8)])
 coef=v.copy()
 for bit in (1,2,4):
  for i in range(8):
   if i&bit:coef[i]-=coef[i^bit]
 phi=np.zeros((3,8))
 for order in itertools.permutations([0,1,2]):
  mask=0
  for j in order:
   phi[j]+=(v[mask|(1<<j)]-v[mask])/6;mask|=1<<j
 for j in range(3):
  assert np.allclose(phi[j],sum(coef[i]/i.bit_count()for i in range(1,8)if i&(1<<j)),atol=1.e-14,rtol=0)
 assert np.allclose(phi.sum(0),v[7]-v[0],atol=1.e-14,rtol=0)
 if metric=='conversion':assert abs(coef[[3,5,6,7]]).max()<1.e-15
 for label,z in list(zip(['E','M','L'],phi))+list(zip(['E only','M only','EM','L only','EL','ML','EML'],coef[1:])):
  yield dict(metric=metric,label=label,**interval(z),**dict(zip(books,z)))
def development():
 groups=assignment()
 x=targets('dev',dev)
 s=json.loads((R/'selection.json').read_text())
 assert s['selected']==min([3,5,6],key=lambda i:x['m'+str(i),'kl'].mean())
 for k,v in s['mean'].items():assert abs(x['m'+k,'kl'].mean()-v)<1e-14
 return x,groups,'m'+str(s['selected'])
def main():
 d,groups,winner=development()
 x=targets('test',test);x.update(local(groups))
 assert len({r['token_sha256']for tag in ['dev','test'] for r in read(tag+'_manifest')})==32
 before={r['sha256']for f in [old/'heldout.json',Path('results/test.json')]for r in json.loads(f.read_text())}
 assert before.isdisjoint({r['token_sha256']for r in read('test_manifest')})
 write('means',[dict(panel=p,arm=a,metric=m,mean=z.mean())for p,t in [('dev',d),('test',x)]for (a,m),z in t.items()])
 write('bybook',[dict(arm=a,metric=m,**dict(zip(books,average(z))))for (a,m),z in x.items()])
 comp=[]
 for l,r in [('m7','m0'),(winner,'m0'),(winner,'m7'),('endpoint','m0'),('endpoint','removed'),('fixed','m0'),('fixed','m7'),('m0','rdigital')]:
  for m in metrics+['conversion','dense','score']:
   if (l,m) in x and (r,m)in x:
    left=x[l,m];right=x[r,m]
    row=dict(left=l,right=r,metric=m,leftmean=left.mean(),rightmean=right.mean(),passage_wins=int((left<right).sum()),**interval(average(left-right)))
    comp.append(row)
    if m=='kl':print(l,r,round(row['delta'],6),round(row['lo'],6),round(row['hi'],6),row['p'])
 write('pairs',comp)
 write('bands',[row for m in ['kl','kld','nll','conversion'] for row in attribution(x,m)])
 print('PASS decoder, assignments, panels and intervention identities')
if __name__=='__main__':main()
