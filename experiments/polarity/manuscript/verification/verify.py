"""Read-only checks on the two hardware tables, the figure inputs and the matched comparison."""
import csv, re
from pathlib import Path
if not __debug__: raise RuntimeError("Run with Python assertions enabled")
here=Path(__file__).resolve().parent
root=here.parents[1]
def rows(filepath):
    with open(root/filepath, newline='') as f: return list(csv.DictReader(f))
def norm(x): return re.sub(r'\s','',x)
body=(here.parent/'results.tex').read_text()
flat=norm(body)
layout=rows('hardware/results/physical.csv')+rows('rail/hw/results/physical.csv')
blocks=[('typical','polarity',1000,'Sign encoder'),('SS-driven','linearcode',1600,'Score unit'),
        ('slow','direct',1600,'Pairwise sums'),('slow','signeddot',1600,'Six-term sum')]
areas=[];times=[]
for flow,top,period,name in blocks:
    group=[r for r in layout if r['flow']==flow and r['top']==top]
    sel=[r for r in group if int(r['period'])==period]
    assert sorted(x['corner'] for x in sel)==['FF','SS','TT']
    assert all(int(x[k])==0 for x in sel for k in ['drc','unmatched','electrical'])
    (cells,area),={(int(x['post_cells']),float(x['post_um2'])) for x in sel}
    setup,hold=[min(float(x[k]) for x in sel) for k in ('setup','hold')]
    assert min(setup,hold)>0
    areas.append(area);times.append(setup)
    line=f'{name}&{cells:,}&{area:.2f}&{period/1000:.1f}&{setup:.2f}&{hold:.2f}'
    assert norm(line) in flat,line
    if period!=1000:
        worst=min(float(x['setup']) for x in group if x['period']=='1000')
        assert worst<0 and f'{worst:.2f}' in body
    print(line.replace('&','  '))
assert f'{100*(1-areas[3]/areas[2]):.2f}' in body and f'{times[3]-times[2]:.2f}' in body
test=(root/'hardware/results/check.txt').read_text()
assert test.startswith('PASS ')
for k in ('tiles','terms','held'):
    assert f"{int(re.search(k+'=([0-9]+)',test)[1]):,}" in body
records=rows(here/'replay.csv')
assert len(records)==4
total=0
for tag,n,heads in [('q',41,7),('s',77,3)]:
    path=root/'joint/results'
    assert (here/(tag+'_inputs.csv')).read_bytes()==(path/(tag+'_inputs.csv')).read_bytes()
    windows={x['window'] for x in rows(here/(tag+'_inputs.csv'))}
    assert len(windows)==8
    local=rows(path/(tag+'_local.csv'))
    by_arm={}
    for arm,policy in [('base','Identity'),('fixed','Balanced')]:
        rec,=[r for r in records if r['model']==tag and r['arm']==arm]
        data=[x for x in local if x['arm']==arm]
        keys={(x['window'],int(x['group'])) for x in data}
        assert len(keys)==len(data)==int(rec['group_windows'])==8*n
        assert {k[0] for k in keys}==windows
        count=sum(int(x['rows']) for x in data)
        clips=sum(int(x['clips']) for x in data)
        assert count==int(rec['scores'])==int(rec['verified_logits'])
        m=2*heads
        assert all(int(x['rows'])%m==0 for x in data)
        assert int(rec['sign_vectors'])==len(keys)*m+count//m
        flag=int(rec['at_code_15']);extra=int(rec['excess_flags'])
        assert clips==int(rec['clipped'])==flag-extra and clips<=flag<=count
        assert f'{policy}&{flag:,}&{clips:,}&{extra:,}' in flat
        if arm=='fixed':assert f'{100*extra/flag:.2f}' in body
        by_arm[arm]=(clips,sum(float(x['score']) for x in data))
        total+=count
    for i in [0,1]:
        assert f"{100*(1-by_arm['fixed'][i]/by_arm['base'][i]):.2f}" in body
assert total==33095680 and f'{total:,}' in body and f'{total//2:,}' in body
print(f'PASS  {total:,} verified outputs, {total//2:,} scores, two masks')

