"""Exploratory calibration. Compare raw score fitting and softmax-Jacobian projection."""
from local import *
def gram(a,b,c):
 def dot(x,y):return float((x*y).double().mean())
 return np.array([dot(a,a),dot(a,b),dot(b,b),dot(a,c),dot(b,c),dot(c,c)])
def optimize(gm,b,gain=None):
 aa,ab,bb,ac,bc,cc=gm
 p=aa+2*b*ab+b*b*bb;q=ac+b*bc
 if gain is None:gain=float(np.clip(q/max(p,1e-30),.94,1.12))
 return p*gain*gain-2*gain*q+cc,gain
def solve():
 base=read('search');rr=[];choices=[];cost=[];begin=time.time()
 for tup in cache(list(calibrate()),frozen()):
  g,u,mult,exact,ix,v,tail,sv,truth,d,peak=tup
  active=t.ones(P,dtype=t.bool);active[ix]=False
  prob=t.cat((exact,tail),2).softmax(-1)[:,:,:P]
  def project(x):
   t0=prob*x
   return t0@v-t0.sum(-1,True)*truth
  y=exact*active
  yp=project(y)
  per=[];grams={}
  for f in FG:
   a,b=signed(u,f);s=mult*(f/15)*active
   a=a*s;b=b*s
   for mode,gm in [('jac',gram(project(a),project(b),yp)),('raw',gram(a,b,y))]:
    grams[mode,f]=gm
    for boost in range(5):
     loss,gain=optimize(gm,boost)
     per.append(dict(group=g,method=mode,fs=f,b=boost,gain=gain,estimate=loss))
    rr.append(dict(group=g,method=mode,fs=f,**dict(zip(['aa','ab','bb','ac','bc','cc'],gm))))
  grid=[r for r in base if int(r['group'])==g]
  for mode in ('jac','raw'):
   for tag,flag in [('plain','uniform'),('flex','endpoint')]:
    opt=min((r for r in per if r['method']==mode and (tag=='flex' or r['b']==0)),key=lambda r:r['estimate'])
    choices.append(dict(arm=mode+'_'+tag,**opt))
    candidates=[r for r in grid if int(r[flag])]
    win=min(candidates,key=lambda i:optimize(grams[mode,float(i['fs'])],int(i['b']),float(i['gain']))[0])
    cost.append(dict(group=g,arm=mode+'_'+tag,selected=float(win['digital']),minimum=min(float(r['digital'])for r in candidates),fs=win['fs'],gain=win['gain'],b=win['b']))
  print(g,round(time.time()-begin,1),flush=True)
 write('moments_fit',rr);write('projected',choices);write('proxy_regret',cost)
def transfer():
 pol=settings()
 for r in read('projected'):pol[int(r['group']),r['arm']]=(float(r['fs']),float(r['gain']),int(r['b']))
 arms=['raw_plain','jac_plain','raw_flex','jac_flex','uniform','endpoint']
 a=[]
 for kind,items in [('even',list(panel())),('odd',list(holdout()))]:
  for j in (0,8):
   batch=items[j:j+8]
   while not all((C/(w+'.pt')).exists()for w,_ in batch):
    if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError('missing caches')
    time.sleep(2)
   for tup in cache(batch,frozen()):
    g=tup[0];cfg={arm:pol[g,arm]for arm in arms}
    results=dict(evaluate(tup,sorted(set(cfg.values()))))
    for arm,k in cfg.items():
     for e,(name,_) in enumerate(batch):
      val=results[k][e]
      a.append(dict(panel=kind,window=name,group=g,arm=arm,conversion=val[0],dense=val[1]))
   print(kind,j,len(a),flush=True)
 write('proxy_transfer',a)
if __name__=='__main__':solve();transfer()
