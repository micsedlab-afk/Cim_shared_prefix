"""Paired change in attention probability per clipped score, by book, at fixed range.
Run from experiments/polarity with Python 3. No new model evaluation or selection.
"""
from pathlib import Path
import math
import csv
from statistics import median
from collections import defaultdict

root=Path('joint/results')

def rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))

def report(p, records):
    with (root/p).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(records)

def main():
    grouped=defaultdict(dict)
    for x in rows(root/'panel_books.csv'):
        arm={'orig':'base','balance':'fixed'}.get(x['arm'], x['arm'])
        k=x['model'],x['panel'],x['book']
        assert arm not in grouped[k]
        grouped[k][arm]=x
    data=[]
    for (model,panel,book),pair in grouped.items():
        b,z=pair['base'],pair['fixed']
        assert b['windows']==z['windows'] and b['scores']==z['scores']
        num=int(b['scores'])
        # Position 0 and 8 for every query head in each active group.
        queries=int(b['windows'])*2*dict(q=41*7,s=77*3)[model]
        def counts(x):
            k=num*float(x['clip'])
            assert abs(k-round(k))<1e-6 and 0<k<=num
            return round(k),queries*float(x['mass'])/round(k)
        nb,pb=counts(b)
        nf,pf=counts(z)
        boundary=nb/nf
        y=pf/pb
        ratio=float(z['mass'])/float(b['mass'])
        assert math.isclose(ratio,y/boundary,rel_tol=1e-12)
        data.append(dict(model=model,panel=panel,book=book,windows=b['windows'],
                         queries=queries,scores=num,base_clips=nb,fixed_clips=nf,
                         base_mean_probability=pb,fixed_mean_probability=pf,
                         break_even=boundary,probability_ratio=y,mass_ratio=ratio))
    assert len(data)==48
    summary=[]
    for model in 'qs':
        for panel in ['initial','followup','current','all']:
            a=[r for r in data if r['model']==model and (panel=='all' or panel==r['panel'])]
            assert len({r['book'] for r in a})==len(a)==(24 if panel=='all' else 8)
            v=[r['probability_ratio'] for r in a]
            summary.append(dict(model=model,panel=panel,titles=len(a),min_ratio=min(v),
                           median_ratio=median(v),max_ratio=max(v),
                           higher_probability=sum(y>1 for y in v),
                           higher_mass=sum(r['mass_ratio']>1 for r in a),
                           lower_count=sum(r['break_even']>1 for r in a)))
    report('exposure.csv',data)
    report('exposure_summary.csv',summary)
    for r in summary:
        if r['panel']=='all':print(r)
if __name__=='__main__':main()
