"""Work counts from the full loss matrices. No runtime is inferred from this replay."""
from certificate import replay,read,write,Path,old,np
def main():
 settings=sorted(set((float(r['fs']),float(r['gain']))for r in read('search',old) if r['uniform']=='1'))
 anchor=[settings.index((f,s))for f in (156,187.65,200,224)for s in (.98,1.02,1.06,1.10)]
 rng=np.random.default_rng(31292);n=64
 choices=[rng.choice(240,16,replace=False)for _ in range(n)]
 perms=[rng.permutation(112)for _ in range(n)]
 # One independent random pilot grid or row permutation per trial, shared over all groups.
 data=[]
 for r in read('comparison'):
  g=int(r['group']);a=np.load(Path('transfer/build')/f'p{g}.npz')['bank']
  best=min(anchor,key=a.sum(1).__getitem__)
  def work(grid,order):
   eq=a[grid].sum(1)
   sel=grid[int(eq.argmin())];cap=a[sel].sum()
   if order is None:order=np.argsort(-a[sel],kind='stable')
   left=np.setdiff1d(np.arange(240),grid);num=1792;prev=0
   # Only counters use cumulative sums. A numerical near-tie is rechecked in canonical order.
   v=np.cumsum(a[left][:,order],1)
   for stop in (2,6,14,30,54,82,112):
    if prev:
     part=v[:,prev-1]
     z=np.where(abs(part-cap)<=1.e-12*max(cap,1.e-30))[0]
     if len(z):
      tmp=np.zeros((len(z),112));tmp[:,order[:prev]]=a[left[z]][:,order[:prev]]
      part[z]=tmp.sum(1)
     active=int(np.sum(part<=cap))
    else:active=len(left)
    num+=((active+15)//16)*16*(stop-prev);prev=stop
   return num
  for sort in (True,False):
   assert replay(a,anchor,sort)[1]==work(anchor,None if sort else np.arange(112))
  for j in range(n):
   data.append(dict(group=g,trial=j,random_pilot=work(choices[j],None),random_order=work(anchor,perms[j])))
 write('sensitivity',data)
 print('PASS 64 pilot and 64 query-order controls')
if __name__=='__main__':main()
