"""Recompute all paired contrasts from the distributed records without model weights."""
import csv,sys,itertools,math
from pathlib import Path
import numpy as np
B=Path('balance/build');R=Path('balance/results')
def read(k):return list(csv.DictReader(open(R/(k+'.csv'))))
def out(k,rows):
 with open(R/(k+'.csv'),'w')as f:
  c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def sub(a,**kw):return [r for r in a if all(r[k]==v for k,v in kw.items())]
def total(a,k):return sum(float(r[k])for r in a)
def mean(a,k):return total(a,k)/len(a)
def key(r):return r['window'],r['group']
def tab(a):return {key(r):r for r in a}
def book(r):return r['window'].split('_')[0]
def eq(a,b):assert math.isclose(a,b,abs_tol=1.e-13,rel_tol=1.e-11),(a,b)
dist=[];rows=[];counts=[];sweep=[]
draw=np.random.default_rng(4103).integers(0,8,(50000,8))
pm=np.array(list(itertools.product([-1,1],repeat=8)))
def pair(tag,panel,k,x,y,a,b):
 a=np.array(a);b=np.array(b);d=b-a
 assert len(d)==8 and np.all(np.isfinite(d))
 lo,hi=np.percentile(d[draw].mean(1),[2.5,97.5])
 p=np.mean(abs((pm*d).mean(1))>=abs(d.mean())-1.e-15)
 dist.append(dict(model=tag,panel=panel,metric=k,ref=x,arm=y,base=a.mean(),value=b.mean(),delta=d.mean(),lo=lo,hi=hi,lower=int(sum(d<0)),flip=p))
def check_masks(tag,n):
 m=read(tag+'_mask')
 assert len(m)==4*n and len(set((x['group'],x['policy'])for x in m))==4*n
 assert all(len(x['mask'])==64 and x['mask'][0]=='0'and set(x['mask'])<=set('01')for x in m)
 if '--raw' not in sys.argv:return
 a=np.load(B/(tag+'_gram.npz'),allow_pickle=False)
 assert len(a.files)==n
 for g in a.files:
  G=a[g];assert G.shape==(64,64) and np.array_equal(G,G.T)
  off=G-np.diag(np.diag(G))
  seeds=np.random.default_rng(93001+int(g)).choice([-1.,1.],size=(32,64));seeds[0]=1
  for x in sub(m,group=g):
   s=np.array([1 if b=='0' else -1 for b in x['mask']])
   eq(float(x['train_risk']),s@G@s/int(x['rows']))
   pol=x['policy']
   if pol in ('orig','random'):
    z=seeds[int(pol=='random')]
   else:
    # Replay every start independently, including deterministic first-index ties.
    sense=1 if pol=='balance' else -1
    assert pol in ('balance','stress') and min(-4*s*(off@s)*sense)>=0
    def descend(u):
     z=u.copy()
     for _ in range(2048):
      d=-4*sense*z*(off@z);j=d.argmin()
      if d[j]>=0:return z
      z[j]*=-1
     raise ValueError('nonconvergence')
    z=min(map(descend,seeds),key=lambda v:sense*(v@G@v))
   assert np.array_equal(s,z*z[0])
 print(tag,'matrix replay PASS',len(a.files))
def exact(tag,n,w):
 a=read(tag+'_exact');l=read(tag+'_local');m=read(tag+'_mass')
 assert len(a)==n*w==len(tab(a)) and len(l)==4*len(a) and len(m)==2*len(a)
 ks='never safe_here avoidable forced outside unknown orig balance fixed induced bal_avoidable'.split()
 for arm in ['orig','balance']:
  loc=tab(sub(l,arm=arm));mass=tab(sub(m,arm=arm))
  for r in a:
   z=loc[key(r)];u=mass[key(r)];c={k:int(r[k])for k in ks}
   assert int(r['peak_total'])<=240 and c['unknown']==c['outside']==0
   assert int(z['rows'])==sum(c[k]for k in ks[:4])
   assert c['forced']+c['avoidable']==c['orig']
   assert c['forced']+c['bal_avoidable']==c['balance']==c['orig']-c['fixed']+c['induced']
   assert c[arm]==int(z['clips'])==int(u['clips']) and c['forced']==int(u['forced'])
   eq(float(z['mse']),float(u['normal']))
   eq(float(u['clipped_mass']),float(mass0[key(r)]['clipped_mass'])-float(u['repaired_mass'])+float(u['new_mass'])if arm=='balance'else float(u['clipped_mass']))
  if arm=='orig':mass0=mass
 counts.append(dict(model=tag,rows=int(total(sub(l,arm='orig'),'rows')),max_count=max(int(r['peak_total'])for r in a),**{k:int(total(a,k))for k in ks}))
def panel(tag,pr,n,w):
 stem=tag+('_probe_' if pr else '_');name='followup' if pr else 'initial'
 local=read(stem+'local');dec=read(stem+'targets');diag=read(stem+'diag')
 books=sorted(set(map(book,local)))
 assert len(books)==8 and set(map(book,dec))==set(books)
 arms=['orig','balance']+(['gate']if pr else ['random','stress'])
 dyn=['dense','rdigital','orig','balance']+(['gate']if pr else ['short','short_bal']if tag=='q'else [])
 assert len(local)==n*w*len(arms) and len(dec)==16*w*len(dyn)
 assert len(dec)==len(set((r['arm'],r['window'],r['position'])for r in dec))
 assert len(diag)==w*(len(dyn)-1)
 assert all(int(r['coeff'])==int(r['clip'])==0 and int(r['groups'])==n and int(r['peak_batch'])<=240 for r in diag)
 if pr:
  gt=read(tag+'_gate');assert len(gt)==n
  rules={r['group']:int(r['use'])for r in gt}
  for r in gt:assert int(r['use'])==int(all(float(r['balance_'+k])<float(r['orig_'+k])for k in ['clips','mass','mse']))
  z={u:tab(sub(local,arm=u))for u in arms}
  for k,v in z['gate'].items():
   assert dict(v,arm='gate')==dict(z['balance' if rules[k[1]]else 'orig'][k],arm='gate')
  print(tag,'selected',sum(rules.values()),'of',n)
 else:mass=read(tag+'_mass')
 vals={}
 for u in dict.fromkeys(arms+dyn):
  for b in books:
   r={}
   if u in arms:
    z=[x for x in local if x['arm']==u and book(x)==b];num=total(z,'rows')
    assert len(z)==w*n//8
    r.update(clip=total(z,'clips')/num,score=total(z,'score')/num,mse=mean(z,'mse'))
    if pr:r['mass']=mean(z,'mass')
    elif u in ('orig','balance'):
     j=[x for x in mass if x['arm']==u and book(x)==b]
     r.update(mass=mean(j,'clipped_mass'),risk=total(z,'risk')/num)
     r.update({k:mean(j,k)for k in ('free_floor','free_other','free_all','floor_mass','active_mass','new_mass','repaired_mass')})
   if u in dyn:
    z=[x for x in dec if x['arm']==u and book(x)==b];assert len(z)==16*w//8
    r.update({k:mean(z,k)for k in (['kl','nll','agree','correct']+(['kld']if u!='dense' else []))})
   for k,v in r.items():
    rows.append(dict(model=tag,panel=name,book=b,arm=u,metric=k,value=v))
    vals.setdefault((u,k),[]).append(v)
 pairs=[('orig','balance')]+([('orig','gate'),('balance','gate')]if pr else [('short','short_bal')]if tag=='q'else [])
 for x,y in pairs:
  for (u,k),a in vals.items():
   if u==x and (y,k)in vals:pair(tag,name,k,x,y,a,vals[y,k])
 if not pr:
  for u in ['orig','balance']:
   for k in ('free_floor','free_other','free_all'):pair(tag,name,'mse',u,u+'_'+k,vals[u,'mse'],vals[u,k])
def sensitivity(tag):
 t=read(tag+'_sensitivity');baseline=tab(read(tag+'_exact'))
 assert len(t)==4*len(baseline)
 for curve,f in [('nominal','0.9'),('nominal','1.0'),('nominal','1.1'),('linear','1.0')]:
  a=sub(t,curve=curve,frac=f);assert len(a)==len(baseline) and set(tab(a))==set(baseline)
  for r in a:
   assert 0<=int(r['forced'])<=min(int(r['orig']),int(r['balance']))
   if f=='1.0'and curve=='nominal':
    for k in ('forced','orig','balance'):eq(int(r[k]),int(baseline[key(r)][k]))
  books=sorted(set(map(book,a)));b=[[r for r in a if book(r)==k]for k in books]
  assert len(b)==8
  line=dict(model=tag,curve=curve,frac=f,rows=int(total(a,'rows')))
  for k in ('forced','orig','balance'):line[k]=int(total(a,k))
  for k in ('orig_mass','balance_mass'):line[k]=mean(a,k)
  line['fewer']=sum(total(x,'balance')<total(x,'orig') for x in b)
  line['lighter']=sum(mean(x,'balance_mass')<mean(x,'orig_mass') for x in b)
  sweep.append(line)
  print(tag,curve,f,*(round(100*line[k]/line['rows'],4)for k in ['forced','orig','balance']),*(round(100*line[k],5)for k in ['orig_mass','balance_mass']),line['fewer'],line['lighter'])
def main():
 from witness import check
 check()
 assert __debug__,'do not disable assertions'
 a=read('brute')
 assert len(a)==16 and sum(int(x['dots'])*int(x['partitions'])for x in a)==6291456
 assert all(sum(int(x['code'+str(j)])for j in range(4))==int(x['dots']) for x in a)
 assert all(float(x['max_logit'])<.002 and float(x['mean_kl'])<1e-7 for x in read('smol_reference'))
 grid=read('s_grid');ch=read('s_choice');assert len(ch)==77
 for r in ch:
  f=sub(grid,group=r['group']);assert len(f)==240 and len({(x['fs'],x['gain'])for x in f})==240 and min(f,key=lambda x:float(x['mse']))==r
 ref={(r['window'],r['arm'],r['position']):r for r in csv.DictReader(open('transfer/results/test_targets.csv'))}
 overlap=0
 for r in read('q_targets'):
  k={'orig':'m0','short':'m7','dense':'dense','rdigital':'rdigital'}.get(r['arm'])
  if k:
   assert dict(r,arm=k)==ref[r['window'],k,r['position']]
   overlap+=1
 assert overlap==1024
 for tag,n,w in [('q',41,16),('s',77,8)]:
  check_masks(tag,n);exact(tag,n,w);sensitivity(tag);panel(tag,False,n,w)
  if '--initial' not in sys.argv:panel(tag,True,n,8)
 assert sum(r['rows']for r in counts)==25722880
 if '--initial' not in sys.argv:
  out('books',rows);out('contrasts',dist);out('counts',counts);out('sweep',sweep)
 for r in dist:
  if r['metric']in ('clip','mass','mse','score','kl','nll') and r['ref']!='balance' and 'free'not in r['arm']:
   print(r['model'],r['panel'][:1],r['arm'],r['metric'],*(f'{r[k]:.7g}'for k in ['base','value','delta','lo','hi','lower','flip']))
 print('PASS',counts,overlap,'overlapping token results')
if __name__=='__main__':main()
