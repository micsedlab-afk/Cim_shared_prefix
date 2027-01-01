"""Exploratory paired contrast of sign-only and ADC-setting changes."""
from analyze import *
def main():
 rows=[]
 for t in 'qs':
  x=read(t+'_factorial')
  ref={(r['group'],r['window'],r['arm']):r for r in read(t+'_local')}
  for r in x:
   if r['mask']==r['scale']:
    y=ref[r['group'],r['window'],r['mask']]
    for k in ('clips','mass','score','mse','rows'):assert float(r[k])==float(y[k])
  for m,u in itertools.product(['base','joint'],repeat=2):
   a=subset(x,mask=m,scale=u)
   assert len(a)*6==len(ref)
   rows.append(dict(model=t,mask=m,scale=u,clip=total(a,'clips')/total(a,'rows'),mass=mean(a,'mass'),score=total(a,'score')/total(a,'rows'),mse=mean(a,'mse')))
  x=read(t+'_bounds')
  q={(r['window'],r['group'],r['arm']):r for r in x}
  for w,g,u in q:
   l=q[w,g,'base'];r=q[w,g,'joint']
   for k in ['low','diglow','mid','dighigh','high']:
    a=float(l['fs'])-float(r['fs']);b=int(r[k])-int(l[k]);assert a*b>=0 and (a or b==0)
 save('factorial',rows)
if __name__=='__main__':main()
