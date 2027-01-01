"""Reconcile NumPy event transitions with the original aggregate records."""
from analyze import *
def main():
 rows=[]
 for t in 'qs':
  x=read(t+'_transitions')
  local={(r['window'],r['group'],r['arm']):r for r in read(t+'_local')}
  forced={(r['window'],r['group']):int(r['mid'])for r in read(t+'_bounds') if r['arm']=='base'}
  assert len(x)==len(forced)==len({(r['window'],r['group']) for r in x})
  parts=['removed','added','common','clear']
  for r in x:
   k=r['window'],r['group']
   assert int(r['common'])>=forced[k]
   for arm,event in [('base','removed'),('fixed','added')]:
    a=local[k+(arm,)]
    assert int(a['rows'])==sum(int(r[j]) for j in parts)
    assert int(a['clips'])==int(r[event])+int(r['common'])
    assert abs(float(a['mass'])-float(r[event+'_mass'])-float(r['common_mass']))<1e-12
  for event in parts:
   rows.append(dict(model=t,event=event,count=int(total(x,event)),mean_mass=mean(x,event+'_mass')))
 save('paired',rows)
if __name__=='__main__':main()
