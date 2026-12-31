from pathlib import Path
import numpy as np,csv,math,json
R=Path('results')
def read(s):return list(csv.DictReader((R/(s+'.csv')).open()))
def write(s,rr):
 with (R/(s+'.csv')).open('w')as f:
  w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
arms=['dense','base','random','sign','scale','joint','digital']
keys=['kl','nll','agree','correct']
def results():
 r=read('targets');assert len(r)==16*16*7
 names=sorted({x['window'] for x in r})
 assert names==[f'{b}_{i:02d}' for b in [1228,1661] for i in range(2,18,2)]
 a=np.full((7,16,16,4),np.nan)
 for v in r:
  idx=arms.index(v['arm']),names.index(v['window']),int(v['position'])
  assert np.isnan(a[idx]).all()
  a[idx]=[float(v[k])for k in keys]
 assert np.isfinite(a).all() and (a[...,0]>=-1e-10).all() and not a[0,:,:,0].any()
 b=a.mean(2)
 write('passages',[dict(window=n,arm=s,**dict(zip(keys,b[i,j])))for j,n in enumerate(names)for i,s in enumerate(arms)])
 means=[]
 for book,sl in [('both',slice(None)),('Darwin',slice(8)),('Doyle',slice(8,None))]:
  c=b[:,sl,:].mean(1)
  for s,x in zip(arms,c):
   means.append(dict(book=book,arm=s,**dict(zip(keys,x)),ppl=math.exp(x[1]),excess=math.expm1(x[1]-c[0,1])))
 write('means',means)
 rng=np.random.default_rng(22741)
 idx=np.c_[rng.integers(8,size=(50000,8)),8+rng.integers(8,size=(50000,8))]
 tests=[]
 for left,right in [('joint','scale'),('sign','base'),('joint','base'),('random','base'),('scale','base'),('joint','digital'),('base','digital'),('joint','dense'),('digital','dense')]:
  diff=b[arms.index(left)]-b[arms.index(right)]
  for i,key in enumerate(keys):
   d=diff[:,i];lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
   loo=(d.sum()-d)/15
   tests.append(dict(left=left,right=right,metric=key,delta=d.mean(),lo=lo,hi=hi,negative=sum(d<0),Darwin=d[:8].mean(),Doyle=d[8:].mean(),min_loo=min(loo),max_loo=max(loo)))
 write('pairs',tests)
 diag=read('diag');assert len(diag)==16*6*41
 print('PASS',len(r),'arm-targets',max(int(d['batch_max']) for d in diag),'max plane',sum(int(d['coeff']) for d in diag),'clamped coefficients',sum(int(d['clip'])for d in diag),'out-of-range logits')
 print(*[(u['arm'],round(u['kl'],6),round(u['nll'],6))for u in means[:7]])
if __name__=='__main__':results()
def local():
 r=read('mechanism')
 assert len(r)==len({(i['window'],i['group']) for i in r})==656
 assert max(int(i['ideal_max'])for i in r)<=2
 assert max(int(i['max_delta'])for i in r)<=30
 n=sorted({i['window']for i in r})
 z=np.array([[np.mean([float(i[a])for i in r if i['window']==u])for u in n]for a in ('base','sign','scale','joint')])
 rng=np.random.default_rng(22741)
 idx=np.c_[rng.integers(8,size=(50000,8)),8+rng.integers(8,size=(50000,8))]
 j=[]
 for a,b,x,y in [(1,0,'sign','base'),(3,2,'joint','scale'),(3,0,'joint','base')]:
  c=z[a];d=z[b]
  lo,hi=np.quantile((c-d)[idx].mean(1),[.025,.975])
  j.append(dict(left=x,right=y,mse=c.mean(),reference=d.mean(),delta=(c-d).mean(),lo=lo,hi=hi,wins=sum(c<d),Darwin=(c-d)[:8].mean(),Doyle=(c-d)[8:].mean()))
 write('local',j)
if __name__=='__main__':local()
