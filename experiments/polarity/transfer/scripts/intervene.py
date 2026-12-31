"""Factorial intervention on frozen parameter choices, with no refitting."""
import csv,json,hashlib,sys,time,os
from pathlib import Path
import decode as core
from corpus import items,B,R,BOOKS,sha
from model import t,C
from holdout import holdout
from fit_endpoint import frozen,groups,read
labels=['dense','rdigital']+['m'+str(i) for i in range(8)]+['fixed','endpoint','removed']
def choose():
 pol=core.policies()
 for r in read('screen'):
  if r['arm']=='uniform' and r['method'] in ('jac','spread'):
   pol[int(r['group']),{'jac':'jac','spread':'fixed'}[r['method']]]=float(r['fs']),float(r['gain']),int(r['b'])
 assert sum(pol[g,'jac']!=pol[g,'uniform'] for g in groups)==16
 for i in range(8):
  for g in groups:pol[g,'m'+str(i)]=pol[g,'jac' if i&(1<<(g//16)) else 'uniform']
 return pol
def panel(test):
 return list(items() if test else holdout())
def folder(name):
 if name.startswith('x'):return B
 if name in ('1228_01','1228_03','1228_05'):return Path('rail/build/threadcheck')
 return C
def out(path,data):
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(data));tmp.replace(path)
def dump(name,rows):
 with open(R/(name+'.csv'),'w')as f:
  x=csv.DictWriter(f,fieldnames=rows[0]);x.writeheader();x.writerows(rows)
def run(test,idx=0,n=1):
 t.set_num_threads(1)
 core.arms=labels
 assert t.get_num_threads()==1
 pol,settings=choose(),frozen()
 start=time.time()
 if test:assert (R/'selection.json').exists()
 for j,(name,seq) in enumerate(panel(test)):
  if j%n!=idx:continue
  path=B/(name+'.json')
  if path.exists():continue
  core.C=folder(name)
  assert (core.C/(name+'.pt')).exists(),name
  a,k,v=t.load(core.C/(name+'.pt'),weights_only=True)
  manifest=dict(window=name,token_sha256=sha(a),k_sha256=sha(k),v_sha256=sha(v),prefill=3,decoder=1)
  assert t.equal(a,seq)
  del a,k,v
  rows,d=core.test(name,seq,pol,settings)
  assert len(d)==41*(len(labels)-1)
  diag=[dict(window=name,arm=arm,groups=len(z),clip=sum(i['clip'] for i in z),coeff=sum(i['coeff']for i in z),maxshift=max(i['maxshift'] for i in z),peak_batch=max(i['peak_batch']for i in z)) for arm in labels[1:]for z in [[u for u in d if u['arm']==arm]]]
  out(path,[manifest,rows,diag])
  print(name,round(time.time()-start,1),len(rows),sum(i['clip']+i['coeff']for i in diag),flush=True)
def join(test):
 rows=[];man=[];diag=[]
 for name,s in panel(test):
  a,b,c=json.loads((B/(name+'.json')).read_text())
  assert a['token_sha256']==sha(s)
  man.append(a);rows.extend(b);diag.extend(c)
 tag='test' if test else 'dev'
 dump(tag+'_targets',rows);dump(tag+'_manifest',man);dump(tag+'_diag',diag)
 if not test:
  v={i:sum(r['kl']for r in rows if r['arm']=='m'+str(i))/256 for i in [3,5,6]}
  selected=min(v,key=lambda i:(v[i],i))
  print('Development selection',v,selected)
  out(R/'selection.json',dict(mean=v,selected=selected))
  p=choose()
  dump('assignments',[dict(group=g,layer=g//2,band=g//16,arm=arm,fs=p[g,arm][0],gain=p[g,arm][1],boost=p[g,arm][2])for g in groups for arm in labels[1:]])
if __name__=='__main__':
 assert sys.argv[1] in ('dev','test')
 test=sys.argv[1]=='test'
 if sys.argv[2]=='join':join(test)
 else:run(test,int(sys.argv[2]),int(sys.argv[3]))
