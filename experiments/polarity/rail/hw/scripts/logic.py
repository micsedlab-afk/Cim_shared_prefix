"""Structural Boolean check of two restricted flat gate netlists (no delays)."""
import re,sys,functools,json
from pathlib import Path
assert __debug__
func={};areas={}
for group in ('INVBUF','AO','OA','SIMPLE','SEQ'):
 lib=Path('pdk/'+group+'.lib').read_text()
 for t in re.split(r'(?m)^  cell \(',lib)[1:]:
  typ=t.split(')')[0];area=re.search(r'\barea\s*:\s*([.0-9]+)',t)
  if area:areas[typ]=float(area[1])
  out=re.findall(r'(?m)^      function : "([^"]+)"',t)
  if len(out)==1 and group!='SEQ':
   formula=out[0].translate(str.maketrans('!*+','~&|'))
   assert re.fullmatch(r'[A-Z0-9 &|()~^]+',formula),formula
   func[typ]=compile(formula,'liberty','eval')
  if typ.startswith('DFFHQNx'):
   assert 'clocked_on : "CLK"' in t and 'next_state : "!D"' in t and 'pin (QN)' in t and 'function : "IQN"' in t
def check(top,post):
 nodes={}
 def key(x):return nodes.setdefault(x,len(nodes)+1)
 @functools.lru_cache(None)
 def pattern(n,i):
  return sum(1<<j for j in range(1<<n) if (j>>i)&1)
 def canonical(typ,pins):
  ids=tuple(sorted(set(pins.values())));n=len(ids)
  assert 1<=n<=8
  values={k:pattern(n,ids.index(v)) for k,v in pins.items()}
  truth=eval(func[typ],{'__builtins__':{}},values)&((1<<(1<<n))-1)
  if n==1 and truth==2:return ids[0]
  return key(('node',ids,truth))
 def read(path):
  src=Path(path).read_text()
  assert 'assign ' not in src and src.count('module ')==1
  drivers={};sink={};ids={};area=0;cells=0
  for io,msb,name in re.findall(r'\b(input|output)\s+(?:\[(\d+):0\]\s+)?(\w+);',src):
   for net in ([name] if not msb else [name+'['+str(i)+']' for i in range(int(msb)+1)]):
    if io=='input':ids[net]=key(('input',net))
    else:sink['OUT.'+net]=net
  assert 'clk' in ids
  for typ,inst,c in re.findall(r'(\w+_ASAP7_75t_R)\s+(\S+)\s*\(([^;]*)\);',src):
   if typ=="TAPCELL_ASAP7_75t_R":
    assert not c.strip()
    continue
   cells+=1;area+=areas[typ]
   p=dict(re.findall(r'\.(\w+)\(([^)]+)\)',c))
   assert len(p)==c.count('.')
   if typ.startswith('DFFHQNx'):
    assert set(p)=={'D','QN','CLK'}
    ids[p['QN']]=key(('state',inst));sink['D.'+inst]=p['D'];sink['CLK.'+inst]=p['CLK']
   else:
    assert typ in func,typ
    if 'Y' not in p:
     assert set(p)=={'A'} and 'clk' in p['A']
     continue
    out=p.pop('Y');assert out not in drivers
    drivers[out]=typ,p
  assert cells==src.count('_ASAP7_75t_R')-src.count('TAPCELL_ASAP7_75t_R') and cells>=190
  assert not (set(ids)&set(drivers))
  def trace(net):
   if net not in ids:
    typ,p=drivers[net]
    ids[net]=canonical(typ,{a:trace(b) for a,b in p.items()})
   return ids[net]
  ends={name:trace(wire) for name,wire in sink.items()}
  return ends,cells,round(area,6)
 a,b0,a0=read('netlists/'+top+'.v')
 b,b1,a1=read(post)
 assert set(a)==set(b)
 bad=[k for k in a if a[k]!=b[k]]
 assert not bad,(len(bad),bad[:6])
 counts={k:sum(x.startswith(k+'.') for x in a) for k in ['OUT','D','CLK']}
 assert counts['D']==counts['CLK']>30 and counts['OUT']==18
 return dict(top=top,**counts,mapped_cells=b0,post_cells=b1,mapped_um2=a0,post_um2=a1,unmatched=len(bad))
if __name__=='__main__':
 for top in sys.argv[1:]:
  q=check(top,'build/'+top+'/post.v');print(q)
  Path('results/'+top+'/logic.json').write_text(json.dumps(q,indent=2)+'\n')
