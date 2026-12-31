"""Exploratory equal-trial comparisons. Resample paired passages within books."""
import numpy as np, math
from analyze import read,write
from pathlib import Path
import json,csv
def summarize(d):
 rng=np.random.default_rng(22741)
 idx=np.c_[rng.integers(8,size=(50000,8)),8+rng.integers(8,size=(50000,8))]
 lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
 return dict(delta=d.mean(),lo=lo,hi=hi,negative=sum(d<0),first=d[:8].mean(),second=d[8:].mean(),minloo=(d.sum()-max(d))/15,maxloo=(d.sum()-min(d))/15)
def primary_controls():
 r=read('extra_targets');assert len(r)==16*16*7
 names=sorted({x['window'] for x in r})
 assert names==[f'{b}_{i:02d}' for b in [1228,1661] for i in range(2,18,2)]
 fields=['kl','nll','agree','correct']
 arms=['dense','locked','fine','rotate','scale','joint','digital']
 def cube(rr,arm):
  u={(i['window'],int(i['position'])):i for i in rr if i['arm']==arm}
  assert len(u)==256
  m=np.array([[[float(u[n,p][k])for k in fields]for p in range(16)]for n in names])
  assert np.isfinite(m).all()
  return m
 a=np.stack([cube(r,x)for x in arms]);b=a.mean(2)
 assert not a[0,:,:,0].any()
 means=[]
 for book,sl in [('both',slice(None)),('Darwin',slice(8)),('Doyle',slice(8,None))]:
  c=b[:,sl,:].mean(1)
  for s,x in zip(arms,c):
   means.append(dict(book=book,arm=s,**dict(zip(fields,x)),ppl=math.exp(x[1]),excess=math.expm1(x[1]-c[0,1])))
 write('extra_means',means)
 orig=read('targets');checks=[]
 for arm in ['dense','scale','joint','digital']:
  x=a[arms.index(arm)]-cube(orig,arm)
  for i,key in enumerate(fields):checks.append(dict(arm=arm,metric=key,delta=x[:,:,i].mean(),largest=abs(x[:,:,i]).max()))
 write('repeat_check',checks)
 tests=[]
 for left,right in [('joint','scale'),('joint','fine'),('joint','rotate'),('locked','scale'),('rotate','fine'),('rotate','digital'),('locked','digital'),('fine','digital'),('joint','digital')]:
  diff=b[arms.index(left)]-b[arms.index(right)]
  for i,key in enumerate(fields):tests.append(dict(left=left,right=right,metric=key,**summarize(diff[:,i])))
 write('extra_pairs',tests)
 diag=read('extra_diag');assert len(diag)==16*6*41
 print('PASS secondary decoder, peak count',max(int(d['batch_max']) for d in diag),'clamps',sum(int(d['coeff']) for d in diag),'clips',sum(int(d['clip'])for d in diag))
def local_controls():
 raw=read('sensitivity');rot=read('rotation_test');cal=read('rotation_grid')
 assert len(rot)==2*16*41 and len(cal)==96*41
 assert max(int(d['peak'])for d in rot)<=240
 table=[];stats=[];window=[]
 for tag in ['new','prior']:
  z=[r for r in raw if r['panel']==tag and float(r['mV'])==0]
  r={(i['window'],int(i['group'])):i for i in rot if i['panel']==tag}
  o={(i['window'],int(i['group'])):i for i in z};assert o.keys()==r.keys()and len(o)==656
  n=sorted({k[0]for k in o});g=sorted({k[1]for k in o})
  def block(arm):return np.array([[float(r[w,k]['mse']if arm=='rotate'else o[w,k][arm])for k in g]for w in n])
  keys=['base','sign','scale','joint','locked','without','fine','rotate']
  p={arm:block(arm)for arm in keys}
  for arm,m in p.items():table.append(dict(panel=tag,arm=arm,mse=m.mean(),first=m[:8].mean(),second=m[8:].mean()))
  for j,w in enumerate(n):window.append(dict(panel=tag,window=w,**{arm:mm[j].mean()for arm,mm in p.items()}))
  for left,right in [('joint','scale'),('joint','fine'),('joint','rotate'),('locked','scale'),('rotate','fine'),('joint','without')]:
   d=p[left]-p[right]
   stats.append(dict(panel=tag,left=left,right=right,reduction=100*(1-p[left].mean()/p[right].mean()),groups=int(sum(d.mean(0)<0)),**summarize(d.mean(1))))
 write('control_means',table);write('control_pairs',stats);write('control_passages',window)

def factorial():
 r=read('factor_targets');names=sorted({x['window']for x in r})
 assert len(r)==16*16*7 and len(names)==16
 fields=['kl','nll','agree','correct']
 arms=['dense','rotate','rdigital','aligned','adigital','digital','fine']
 def extract(rr,arm):
  u={(i['window'],int(i['position'])):i for i in rr if i['arm']==arm}
  assert len(u)==256
  v=np.array([[[float(u[n,p][k])for k in fields]for p in range(16)]for n in names])
  assert np.isfinite(v).all()
  return v
 b={a:extract(r,a).mean(1)for a in arms}
 assert not b['dense'][:,0].any()
 dup=read('extra_targets')
 duplicate=[dict(arm=a,max_diff=np.abs(extract(r,a)-extract(dup,a)).max()) for a in ('rotate','dense','digital','fine')]
 write('factor_repeat',duplicate)
 means=[];pairs=[]
 for book,sl in [('both',slice(None)),('Darwin',slice(8)),('Doyle',slice(8,None))]:
  for s,x in b.items():means.append(dict(book=book,arm=s,**dict(zip(fields,x[sl].mean(0)))))
 write('factor_means',means)
 for left,right in [('rotate','rdigital'),('aligned','adigital'),('rotate','aligned'),('rdigital','adigital'),('rotate','fine'),('rdigital','digital'),('rotate','digital'),('adigital','digital'),('interaction','zero')]:
  diff=b[left]-b[right]if left!='interaction'else (b['rotate']-b['rdigital'])-(b['aligned']-b['adigital'])
  for i,key in enumerate(fields):pairs.append(dict(left=left,right=right,metric=key,**summarize(diff[:,i])))
 write('factor_pairs',pairs)
 diag=read('factor_diag');assert len(diag)==16*6*41
 print('PASS matched decoder, peak count',max(int(d['batch_max']) for d in diag),'clamps',sum(int(d['coeff']) for d in diag),'clips',sum(int(d['clip'])for d in diag))

def split_errors():
 z=read('ablation')
 assert len(z)==len({(r['window'],r['group'],r['arm']) for r in z})==2*16*41*5
 vals=[];stats=[];keys=['quant','converter','cross','mse']
 for tag in ['new','prior']:
  data={};u=sorted({r['window']for r in z if r['panel']==tag})
  assert len(u)==16
  for a in ['scale','joint','fine','aligned','rotate']:
   m=np.array([[float(r[k])for k in keys]for w in u for r in z if r['window']==w and r['arm']==a]).reshape(16,41,4)
   assert abs(m[:,:,:3].sum(2)-m[:,:,3]).max()<1e-12
   data[a]=m.mean(1)
   vals.append(dict(panel=tag,arm=a,**dict(zip(keys,m.mean((0,1))))))
  for a,b in [('rotate','fine'),('rotate','aligned'),('joint','fine'),('joint','scale')]:
   for i,k in enumerate(keys):stats.append(dict(panel=tag,left=a,right=b,measure=k,**summarize(data[a][:,i]-data[b][:,i])))
  for a in ['scale','joint','aligned']:assert np.allclose(data[a][:,0],data['fine'][:,0],rtol=0,atol=1e-10)
 write('split_means',vals);write('split_pairs',stats)
 print('PASS attention error partition, both panels')

def saturation():
 z=read('ablation')
 vals=[]
 for tag in ['new','prior']:
  for arm in ['scale','joint','fine','aligned','rotate']:
   rows=[i for i in z if i['panel']==tag and i['arm']==arm]
   sums={k:sum(int(r[k])for r in rows)for k in ('total','saturated','changed','beyond2','nonzero','erased','zero','opposite')}
   assert sums['total']==9175040 and sums['erased']<=min(sums['nonzero'],sums['zero'])
   vals.append(dict(panel=tag,arm=arm,**sums,max_delta=max(int(r['max_delta'])for r in rows)))
 write('saturation',vals)
 old=list(csv.DictReader(open('previous/results/passages.csv')))
 ref=list(csv.DictReader(open('previous/results/effects.csv')))
 for metric in ['nll','kl']:
  def get(a):
   d={i['window']:float(i[metric])for i in old if i['panel']=='later' and i['arm']==a}
   assert len(d)==16
   return np.array([d[k]for k in sorted(d)])
  for tag in ['h8','h7mid']:
   c=get('C_h7')-get('C_'+tag);d=get('D_h7')-get('D_'+tag)
   for label,x in [('C',c),('D',d),('interaction',c-d)]:
    v=next(r for r in ref if r['panel']=='later' and r['metric']==metric and r['test']==label+'_h7_'+tag)
    assert abs(x.mean()-float(v['delta']))<1e-12
 print('PASS saturation and archived placement means')
if __name__=='__main__':
 primary_controls()
 local_controls()
 factorial()
 split_errors()
 saturation()
