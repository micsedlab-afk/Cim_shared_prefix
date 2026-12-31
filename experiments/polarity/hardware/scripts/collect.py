"""Cross-check post-route metrics, extracted timing and structural comparison."""
import csv,json,re,sys
from pathlib import Path
assert __debug__
def grab(s,p):return re.search(p,s)[1]
def write(name,items):
 with open('results/'+name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def get(root,top):
 d=root/'build'/top;r=root/'results'/top
 l=json.loads((r/'logic.json').read_text())
 m=json.loads((d/'metrics.json').read_text())
 assert m['route__drc_errors']==0 and 'ROUTED 1' in (d/'log').read_text() and not (r/'drc.rpt').stat().st_size
 assert (d/'post.spef').read_text().count('*D_NET ')>150
 assert l['unmatched']==0
 assert abs(l['post_um2']+.108*.27*(m['design__instance__count']-l['post_cells'])-m['design__instance__area'])<.01
 for p in ([1000]if root==Path('.') else [1000,1600]):
  for c in ('TT','SS','FF'):
   def rd(ext):return (r/f'{c}_{p}.{ext}').read_text()
   log=rd('log');a=rd('annotation')
   assert 'Found 0 partially unannotated drivers.'in a
   assert all(re.fullmatch(r'clkload\d+/Y',x.strip()) for x in a.splitlines() if x.startswith(' ') and x.strip())
   def slack(mode):
    raw=float(grab(rd(mode),r'([-0-9.]+)\s+slack \('))
    assert abs(raw-float(grab(log,'worst slack '+mode+' ([-0-9.]+)')))<.002
    return raw
   yield dict(flow='typical'if root==Path('.')else 'slow',**l,with_taps=m['design__instance__area'],wire=m['route__wirelength'],drc=m['route__drc_errors'],period=p,corner=c,setup=slack('max'),hold=slack('min'),electrical=rd('electrical').count('VIOLATED'),launch=grab(rd('max'),r'Startpoint: (\S+)'),capture=grab(rd('max'),r'Endpoint: (\S+)'))
rows=[]
for d,names in [('.', ['direct','signeddot','offsetdot','corrected','paired','polarity']),('slow',['direct','signeddot'])]:
 for top in names:
  if not Path(d,'results',top,'logic.json').exists() and len(sys.argv)>1:continue
  rows.extend(get(Path(d),top))
write('physical',rows)
for row in rows:
 print(*[row[k]for k in ('flow','top','corner','period','with_taps','post_um2','setup','hold','electrical')])
