"""Descriptive recurrence of the unchanged fixed intervention. No pooled inference."""
from pathlib import Path
import math,csv,statistics
from collections import defaultdict
def tab(k):return list(csv.DictReader(open(k+'.csv')))
def save(k,data):
 with open('joint/results/'+k+'.csv','w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');w.writeheader();w.writerows(data)
def book(row):return row['window'].split('_')[0][1:]
def check(a,b):
 assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-13),(a,b)
def mean(x,col):return statistics.fmean(float(i[col])for i in x)
def fixed(t):
 ref=tab('rail/results/policy') if t=='q' else tab('balance/results/s_choice')
 g0={i['group']:i for i in ref if i.get('arm','uniform')=='uniform'}
 mask={(i['group'],i['policy']):i['mask'] for i in tab('balance/results/'+t+'_mask')}
 for i in tab('joint/results/'+t+'_policy'):
  if i['arm'] not in ['base','fixed']:continue
  g=i['group']
  assert i['word']==mask[g,'orig' if i['arm']=='base' else 'balance']
  for k in ['fs','gain']:check(i[k],g0[g][k])
 return len(g0)
def main():
 allrows=[];rec=[];ident={}
 old={(r['model'],r['panel'],r['book'][1:],r['arm'],r['metric']):r['value'] for r in tab('balance/results/books')}
 new={(r['model'],book(r),r['arm']):r for r in tab('joint/results/book_means')}
 metrics=['clip','score','mass','mse','kl','nll']
 for t in 'qs':
  n=fixed(t);assert n==dict(q=41,s=77)[t]
  for panel,prefix in [('initial','balance/results/'+t+'_'),('followup','balance/results/'+t+'_probe_'),('current','joint/results/'+t+'_')]:
   loc=tab(prefix+'local');dec=tab(prefix+'targets')
   if panel=='initial':
    mass={(x['window'],x['group'],x['arm']):x['clipped_mass']for x in tab(prefix+'mass')}
    for x in loc:
     if x['arm']in ['orig','balance']:x['mass']=mass[x['window'],x['group'],x['arm']]
   books=sorted(set(book(x)for x in loc));assert len(books)==8
   ident[t,panel]=set(books)
   arms=('base','fixed') if panel=='current'else ('orig','balance')
   size=2 if panel=='initial' and t=='q'else 1
   pairs=defaultdict(list)
   count=0
   for b in books:
    for arm in arms:
     l=[x for x in loc if x['arm']==arm and book(x)==b]
     y=[x for x in dec if x['arm']==arm and book(x)==b]
     assert len(l)==size*n and len(y)==size*16
     rows=sum(int(x['rows'])for x in l)
     if arm==arms[0]: count+=rows
     v=dict(clip=sum(float(x['clips'])for x in l)/rows,score=math.fsum(float(x['score'])for x in l)/rows,
            mass=mean(l,'mass'),mse=mean(l,'mse'),kl=mean(y,'kl'),nll=mean(y,'nll'))
     for k in metrics:
      check(v[k],new[t,b,arm][k] if panel=='current'else old[t,panel,b,arm,k])
      pairs[k,arm].append(v[k])
     allrows.append(dict(model=t,panel=panel,book=b,arm=arm,windows=size,scores=rows,**v))
   for k in metrics:
    a,z=[pairs[k,arm] for arm in arms]
    rec.append(dict(model=t,panel=panel,metric=k,books=len(books),windows=size*8,scores=count,base=statistics.fmean(a),fixed=statistics.fmean(z),lower=sum(j<i for i,j in zip(a,z))))
  assert len(set.union(*(a for (u,p),a in ident.items()if u==t)))==24
  print(t,[(k,sum(i['lower']for i in rec if i['model']==t and i['metric']==k))for k in metrics])
 for p in ['followup','current']:assert ident['q',p]==ident['s',p]
 assert len(set.union(*ident.values()))==32
 save('panel_books',allrows);save('panels',rec)
if __name__=='__main__':main()
