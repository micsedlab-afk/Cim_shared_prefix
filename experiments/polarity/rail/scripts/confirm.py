"""Recompute the secondary decoder comparisons and verify shared arms at all positions."""
from report import *
def main():
 t=read('short_targets');d=read('short_diag')
 assert len(t)==2048 and len(d)==16*7*41
 assert max(int(i['peak_batch'])for i in d)<=240 and not sum(int(i['coeff'])+int(i['clip'])for i in d)
 a=fold(t,win('odd'),['kl','kld','nll','agree','correct'],16,True)
 prior={(r['window'],int(r['position']),r['arm']):r for r in read('odd_targets')}
 for r in t:
  if r['arm']in ['dense','rdigital','uniform','endpoint_full']:
   ref=prior[r['window'],int(r['position']),r['arm'].replace('_full','')]
   assert all(r[k]==ref[k]for k in ['nll','kl','kld','agree','correct'])
 rr=[]
 for l,r in [('uniform_jac','uniform'),('uniform_jac','uniform_raw'),('uniform_jac','uniform_spread'),('endpoint_jac','endpoint_full'),('endpoint_jac','uniform_jac')]:
  for key in ['kl','kld','nll','agree','correct']:rr.append(dict(left=l,right=r,metric=key,**stats(a[l,key],a[r,key])))
 write('short_pairs',rr)
 write('short_means',[dict(arm=k,metric=m,mean=x.mean(),Darwin=x[:8].mean(),Doyle=x[8:].mean()) for (k,m),x in a.items()])
 qq=[]
 for f in ['timing','timing_uniform']:
  arm='uniform'if f.endswith('uniform')else'endpoint'
  timing=read(f)
  assert len(timing)==36
  for k in ('cpu_seconds','wall_seconds'):
   def sel(m):return {(i['group'],i['repeat']):float(i[k])for i in timing if i['method']==m}
   x,y=sel('full'),sel('jac');assert len(x)==18 and x.keys()==y.keys()
   qq.append(dict(arm=arm,metric=k,full=sum(x.values()),screen=sum(y.values()),ratio=sum(x.values())/sum(y.values()),median=np.median([v/y[i]for i,v in x.items()])))
 write('timing_summary',qq)
 print('PASS secondary decoder, 4 replicated arms, 2 matched timing comparisons')
if __name__=='__main__':main()
