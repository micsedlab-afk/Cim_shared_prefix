"""Direct common-state evaluation at two suffix positions on the eight new works."""
import fit_endpoint as fit
from intervene import choose,dump,items,B,labels
from fit_endpoint import t,np,frozen,time,evaluate,signed,P
def run():
 assert t.get_num_threads()==1
 fit.C=B;pol=choose();allseq=list(items())
 results=[];mom=[];start=time.time()
 for i in [0,8]:
  batch=allseq[i:i+8]
  for tup in fit.cache(batch,frozen()):
   g,u,mult,exact,ix,v,tail,sv,truth,d,peak=tup
   cfg={a:pol[g,a]for a in ['m0','m7','fixed','endpoint','removed']}
   values=dict(evaluate(tup,sorted(set(cfg.values()))))
   scale,gain,boost=cfg['endpoint']
   z,j=signed(u,scale)
   active=t.ones(P,dtype=t.bool);active[ix]=False
   s=mult.double()[:,:,active]*(gain*scale/15)
   err=exact[:,:,active].double()-s*z[:,:,active]
   corr=boost*s*j[:,:,active]
   after=(err-corr).square().sum((1,2));before=err.square().sum((1,2))
   assert t.allclose(after-before,(corr.square()-2*corr*err).sum((1,2)),rtol=1.e-10,atol=1.e-8)
   for e,(name,_) in enumerate(batch):
    mom.append(dict(window=name,group=g,count=err[e].numel(),before=before[e].item(),after=after[e].item(),changed=int((corr[e]!=0).sum())))
    for arm,k in cfg.items():
     conv,dense=values[k][e]
     results.append(dict(window=name,group=g,arm=arm,conversion=conv,dense=dense))
  print(i,len(results),time.time()-start,flush=True)
 dump('local',results);dump('scores',mom)
if __name__=='__main__':run()
