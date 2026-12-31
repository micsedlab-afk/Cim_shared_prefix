"""Secondary timing check against the two unmodified search functions of the parent."""
from intervene import dump,choose
from prune import compare,configs
from fit_endpoint import t,cache,calibrate,frozen,evaluate,time
import timing
def run():
 assert t.get_num_threads()==1
 timing.uniform=True;pol=choose()
 cfg=[(f,g,0)for f,g in configs]
 rows=[]
 for i,tup in enumerate(cache(list(calibrate()),frozen())):
  group=tup[0];order=['legacy','projection','sorted']
  for pos,method in enumerate(order[i%3:]+order[:i%3]):
   if method=='sorted':
    engine,r=compare(tup,'sorted')
    f,g=r['fs'],r['gain'];cpu=r['cpu'];wall=r['wall'];del engine
   else:
    start=time.perf_counter();cpu0=time.process_time()
    candidates=cfg if method=='legacy'else timing.screen(tup,cfg)
    fit=evaluate(tup,candidates)
    loss,(f,g,b)=min((float(x[:,0].mean()),c)for c,x in fit)
    cpu=time.process_time()-cpu0;wall=time.perf_counter()-start
   want=pol[group,'jac'if method=='projection'else'uniform']
   rows.append(dict(group=group,method=method,position=pos,fs=f,gain=g,match=int((f,g)==want[:2]),cpu=cpu,wall=wall))
  print(group,round(sum(i['cpu']for i in rows[-3:]),2),flush=True)
 dump('legacy',rows)
if __name__=='__main__':run()
