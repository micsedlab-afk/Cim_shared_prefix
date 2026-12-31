"""Reevaluate the 24-finalist selections on the held-out and prior panels with full normalization."""
from local import *
def validate():
 p=settings();methods=['uniform','endpoint']
 for r in read('screen'):
  if r['method']=='random':continue
  name=r['arm']+'_'+r['method']
  if name not in methods:methods.append(name)
  p[int(r['group']),name]=(float(r['fs']),float(r['gain']),int(r['b']))
 a=[];start=time.time()
 for kind,items in [('even',list(panel())),('odd',list(holdout()))]:
  for j in (0,8):
   batch=items[j:j+8]
   while not all((C/(w+'.pt')).exists()for w,_ in batch):
    if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError('missing caches')
    time.sleep(2)
   for tup in cache(batch,frozen()):
    g=tup[0];cfg={arm:p[g,arm]for arm in methods}
    losses=dict(evaluate(tup,sorted(set(cfg.values()))))
    for arm,k in cfg.items():
     for e,(name,_) in enumerate(batch):
      val=losses[k][e]
      a.append(dict(panel=kind,window=name,group=g,arm=arm,conversion=val[0],dense=val[1]))
   print(kind,j,len(a),time.time()-start,flush=True)
 write('screen_transfer',a)
if __name__=='__main__':validate()
