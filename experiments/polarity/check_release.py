"""Additional independent checks of paired summaries and the three figures. Standard library only."""
import csv
from pathlib import Path
import math
from statistics import median, fmean
from itertools import product
R=Path('joint/results')
def read(k):return list(csv.DictReader((R/(k+'.csv')).open()))
def match(items,**filters):return [r for r in items if all(r[k]==v for k,v in filters.items())]
def total(a,k):return math.fsum(float(r[k])for r in a)
def mean(a,k):return fmean(float(r[k])for r in a)
def eq(x,y):assert math.isclose(x,y,abs_tol=1.e-12,rel_tol=1.e-11),(x,y)
def pairs(a,b,k):
    paired={}
    for v in a:paired[v['window']]=float(v[k])
    return [float(v[k])-paired[v['window']]for v in b]
def check(m,nb,expected,ranges,corner_count):
    v=match(read('summary'),model=m)
    records=read(m+'_local')
    bnd=read(m+'_bounds')
    pol=read(m+'_policy')
    B,J=[match(pol,arm=s)for s in ('base','joint')]
    assert len(B)==len(J)==nb
    assert [len(match(J,kind=c)) for c in ['orig','balance','weighted']]==expected
    for a in ('base','joint'):
        lines=match(bnd,arm=a)
        bounds=[total(lines,c)/total(lines,'rows')*100 for c in ('low','diglow','mid','dighigh','high')]
        assert all(x<=y for x,y in zip(bounds,bounds[1:]))
        if a=='base':assert [round(x,2)for x in bounds]==ranges
        for line in lines:assert int(line['high'])<=int(line['rows'])
    for a in ('base','fixed','retuned','joint','pair','random'):
        sub=match(records,arm=a)
        assert len(sub)==nb*8
        rec,=match(v,arm=a)
        eq(float(rec['mse']),mean(sub,'mse'))
        eq(float(rec['score']),total(sub,'score')/total(sub,'rows'))
        assert 0<mean(match(pol,arm=a),'loss')
    assert mean(J,'loss')<mean(B,'loss')
    x=read(m+'_offsets')
    saved=match(read('corners'),model=m)
    wins=0
    for i in range(16):
        co=format(i,'04b')
        b,j=[match(x,arm=a,corner=co)for a in ('base','joint')]
        assert len(b)==len(j)==8
        wins+=int(mean(j,'mse')<mean(b,'mse'))
        assert (total(j,'clips')<total(b,'clips'))==(m=='q')
        for s,z in [('base',b),('joint',j)]:
            r,=match(saved,arm=s,corner=co)
            eq(mean(z,'mse'),float(r['mse']))
    assert wins==corner_count
    with open('joint/results/book_means.csv')as f:
        books=match(list(csv.DictReader(f)),model=m)
    for a in ['fixed','joint','pair']:
        for k in ['mse','kl','score','clip','nll']:
            d=pairs(match(books,arm='base'),match(books,arm=a),k)
            assert len(d)==8
            observed=abs(math.fsum(d))
            p=sum(abs(math.fsum(w*z for w,z in zip(mask,d)))>=observed-8.e-15 for mask in product([-1,1],repeat=8))/256
            r,=match(read('effects'),arm=a,ref='base',metric=k,model=m)
            eq(float(r['p']),p)
            eq(float(r['diff']),fmean(d))
            if a=='joint' and k in ('mse','kl'):
                assert float(r['lo'])<0<float(r['hi'])
                assert float(r['diff'])*float(r['omit1727'])>0
                if k=='kl':assert sum(z<0 for z in d)==3 and fmean(d)>0
    a=match(read('exposure'),model=m)
    assert len(a)==len({r['book']for r in a})==24
    assert all(1.13<float(r['break_even'])<1.40 and 1<float(r['probability_ratio'])<1.92 for r in a)
    assert sum(float(r['probability_ratio'])>float(r['break_even']) for r in a)==(0 if m=='q' else 20)
    assert round(median(float(r['probability_ratio'])for r in a),3)==(1.113 if m=='q' else 1.415)
    print(m,'PASS: forced intervals, grid choices, offset corners, paired tests, figure coordinates and book medians')
check('q',41,[9,18,14],[1.13,1.56,2.52,3.94,5.34],10)
check('s',77,[25,29,23],[1.66,2.28,3.77,5.93,7.70],16)
assert total(read('exposure'),'scores')==58818560
assert total(match(read('exposure'),panel='current'),'scores')==16547840
print('Total query-key counts PASS')
