"""One-thread calibration search on fixed cached teacher tensors. Paired, alternating schedule."""
from fit_endpoint import *
from project import gram,optimize
uniform='--uniform' in sys.argv
def screen(tup,allcfg):
 g,u,mult,exact,ix,v,tail,sv,truth,d,peak=tup
 active=t.ones(P,dtype=t.bool);active[ix]=False
 prob=t.cat((exact,tail),2).softmax(-1)[:,:,:P]
 def project(x):
  t0=prob*x
  return t0@v-t0.sum(-1,True)*truth
 yp=project(exact*active);loss={}
 for f in sorted(set(k[0]for k in allcfg)):
  a,b=signed(u,f);s=mult*(f/15)*active
  if uniform:
   aa=project(a*s)
   gm=[float(aa.square().double().mean()),0,0,float((aa*yp).double().mean()),0,float(yp.square().double().mean())]
  else:gm=gram(project(a*s),project(b*s),yp)
  for ff,m,h in allcfg:
   if f==ff:loss[ff,m,h]=optimize(gm,h,m)[0]
 return sorted(allcfg,key=loss.get)[:24]
def measure():
 assert t.get_num_threads()==1
 ref=read('screen');results=[]
 cfg=[(f,m,0)for f in FG for m in GG] if uniform else [(f,m,b)for f in F for m in G for b in range(5)]
 bench=groups[::7]
 for tup in cache(list(calibrate()),frozen()):
  g=tup[0]
  if g not in bench:continue
  # Warm up both operations for this group, then alternate order.
  evaluate(tup,screen(tup,cfg))
  for rep in range(3):
   for how in (['full','jac'] if (rep+bench.index(g))%2==0 else ['jac','full']):
    t0=time.perf_counter();cpu=time.process_time()
    group=cfg if how=='full' else screen(tup,cfg)
    fit=evaluate(tup,group)
    v,k=min((float(x[:,0].mean()),c)for c,x in fit)
    host=time.process_time()-cpu;elapsed=time.perf_counter()-t0
    check=next(i for i in ref if int(i['group'])==g and i['arm']==('uniform' if uniform else 'endpoint') and i['method']=='jac')
    expected=float(check['minimum' if how=='full' else 'selected'])
    assert abs(v-expected)<1e-7,(v,expected,g,how)
    results.append(dict(group=g,repeat=rep,method=how,cpu_seconds=host,wall_seconds=elapsed,loss=v))
  write('timing_uniform' if uniform else 'timing',results)
  print(g,round(host,3),round(elapsed,3),flush=True)
 assert len(results)==36
if __name__=='__main__':measure()
