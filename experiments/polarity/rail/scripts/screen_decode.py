"""Exploratory confirmation of the shortlisted policies in the decoder. No target access during fit."""
import decode as core
from decode import CACHE,OUT,read,write,frozen,holdout,time,json,sys
labels=['dense','rdigital','uniform','uniform_jac','uniform_raw','uniform_spread','endpoint_jac','endpoint_full']
def execute():
 core.arms=labels
 pol=core.policies();settings=frozen()
 for g in settings:pol[g,'endpoint_full']=pol[g,'endpoint']
 for r in read('screen'):
  if r['method']=='random':continue
  name=r['arm']+'_'+r['method']
  pol[int(r['group']),name]=float(r['fs']),float(r['gain']),int(r['b'])
 start=time.time()
 shard=int(sys.argv[1])if len(sys.argv)>1 else -1
 a=[];b=[]
 for j,(n,s) in enumerate(holdout()):
  if shard>=0 and j%2!=shard:continue
  dest=CACHE/('screen_'+n+'.json')
  if not dest.exists():
   out=core.test(n,s,pol,settings)
   dest.with_suffix('.tmp').write_text(json.dumps(out));dest.with_suffix('.tmp').replace(dest)
  r,d=json.loads(dest.read_text());a+=r;b+=d
  print(n,round(time.time()-start,1),flush=True)
 if shard==-1:
  write('short_targets',a);write('short_diag',b)
if __name__=='__main__':execute()
