"""Independent check from group records with decimal arithmetic.
Reads neither the derived panel tables nor the implementation of exposure.py.
"""
import csv
from collections import defaultdict
from decimal import Decimal as D
from pathlib import Path
from statistics import median

def read(f):
    with open(f,newline='') as h:
        return list(csv.DictReader(h))
def check(v,w):
    v,w=D(v),D(w)
    assert abs(v-w) <= D('1e-12')*max(abs(v),abs(w)),(v,w)

dst=Path('joint/results')
pairs={(r['model'],r['panel'],r['book']):r for r in read(dst/'exposure.csv')}
assert len(pairs)==48
summaries=read(dst/'exposure_summary.csv')
assert len(summaries)==8
for t,n,m in [('q',41,14),('s',77,6)]:
    pooled=[]
    for panel,base in [('initial',f'balance/results/{t}_mass'),
                       ('followup',f'balance/results/{t}_probe_local'),
                       ('current',f'joint/results/{t}_local')]:
        per=defaultdict(list)
        for r in read(base+'.csv'):
            if r['arm'] not in ['orig','balance','base','fixed']:continue
            book=r['window'][1:].split('_')[0]
            key=(book,r['arm'] in ['balance','fixed'])
            assert int(r.get('queries',m))==m
            per[key].append((r['window'],int(r['group']),D(r['clips']),D(r.get('clipped_mass',r.get('mass')))))
        result=[]
        for book in sorted({k[0] for k in per}):
            v=pairs[t,panel,book]
            P=[];N=[]
            for arm,label in [(False,'base'),(True,'fixed')]:
                rows=per[book,arm]
                assert len(rows)==len(set((w,g)for w,g,_,_ in rows))==n*int(v['windows'])
                assert len(rows)*m==int(v['queries'])
                P.append(sum(p*m for _,_,_,p in rows))
                N.append(sum(k for _,_,k,_ in rows))
                assert N[-1]==int(v[label+'_clips'])
                check(P[-1]/N[-1],v[label+'_mean_probability'])
            r=P[1]*N[0]/(P[0]*N[1])
            check(r,v['probability_ratio'])
            check(N[0]/N[1],v['break_even'])
            check(P[1]/P[0],v['mass_ratio'])
            assert (P[1]>P[0])==(r>N[0]/N[1])
            result.append((r,P[1]>P[0],N[1]<N[0]))
        assert len(result)==8
        pooled.extend(result)
        for label,data in [(panel,result)]+([('all',pooled)] if panel=='current' else []):
            z,=[s for s in summaries if s['model']==t and s['panel']==label]
            y=[a[0]for a in data]
            for f,k in [(min,'min_ratio'),(max,'max_ratio'),(median,'median_ratio')]:
                check(f(y),z[k])
            assert int(z['titles'])==len(data)
            assert int(z['higher_probability'])==sum(x>1 for x in y)
            assert int(z['higher_mass'])==sum(x[1] for x in data)
            assert int(z['lower_count'])==sum(x[2] for x in data)
    print(t,'24 title pairs reconstructed from raw group records')
for t in 'qs':
    diag=read(dst/(t+'_diag.csv'))
    assert len(diag)==56
    assert all(int(r['clip'])==int(r['coeff'])==0 for r in diag)
print('Exposure, per-book thresholds, summaries and decoder overflow checks passed.')
