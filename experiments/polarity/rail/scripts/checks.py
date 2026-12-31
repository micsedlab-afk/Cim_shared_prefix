"""Cross-check calibration, routing, runtime and prefill sensitivity without downloading any data."""
from report import *
from collections import Counter
import math
def extra():
 rr=read('threads_targets')
 assert len(rr)==4*16*8
 prior=read('odd_targets')
 w=sorted(set(r['window']for r in rr));assert w==win('odd')[:4]
 def means(panel,arms,k):
  return np.array([[np.mean([float(r[k])for r in panel if r['window']==u and r['arm']==a])for a in arms]for u in w])
 d=[]
 for a,b in [('endpoint','uniform'),('uniform','old'),('endpoint','removed')]:
  for key in ['kl','kld','nll']:
   base,alt=[means(z,[a,b],key)@[1.,-1.]for z in [prior,rr]]
   d.append(dict(left=a,right=b,metric=key,base=base.mean(),alternative=alt.mean(),largest=max(abs(base-alt)),shift=np.mean(alt-base),panel_shift=np.mean(alt-base)/4))
 write('threads_effects',d)
 raw=read('screen')
 a=[]
 for arm in ['uniform','endpoint']:
  for how in ['jac','raw','spread','random']:
   z=[r for r in raw if r['method']==how and r['arm']==arm]
   assert len(z)==41
   top=sum(float(v['selected'])for v in z);bottom=sum(float(v['minimum'])for v in z)
   a.append(dict(arm=arm,method=how,best=bottom/41,selected=top/41,excess=100*(top/bottom-1),hits=sum(float(i['hit'])for i in z)))
 write('screen_summary',a)
 times=read('timing')
 assert len(times)==36 and len({(i['group'],i['repeat'],i['method'])for i in times})==36
 for k in ('cpu_seconds','wall_seconds'):
  def extract(m):return {(i['group'],i['repeat']):float(i[k])for i in times if i['method']==m}
  f,j=extract('full'),extract('jac');assert all(v>0 for v in [*f.values(),*j.values()])
  x=[v/j[r]for r,v in f.items()]
  print('Timing',k,'full/shortlisted',sum(f.values())/sum(j.values()),'paired median',np.median(x))
 root=D.parent/'hw'/'results'
 phy=list(csv.DictReader((root/'physical.csv').open()))
 assert len(phy)==12
 for row in phy:
  assert all(int(row[k])==0 for k in ['drc','unmatched','electrical'])
  assert float(row['hold'])>=0
  assert (float(row['setup'])<0)==(row['period']=='1000' and row['corner']=='SS')
  logic=json.load(open(root/row['top']/'logic.json'))
  for k in ['post_cells','mapped_cells','D','OUT','post_um2','mapped_um2']:assert float(row[k])==float(logic[k])
 receipt=(root/'replay.txt').read_text().splitlines();assert len(receipt)==4 and all(s.startswith('PASS ')for s in receipt)
 for s,n in zip(receipt,[327680,300000,81920,81920]):assert f'pairs={n} 'in s
 print('PASS 12 STA checks, 4 HDL receipts, paired thread check and shortlist')
if __name__=='__main__':extra()
