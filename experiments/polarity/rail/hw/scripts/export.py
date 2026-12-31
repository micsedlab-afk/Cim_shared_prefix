from pathlib import Path
import sys,json
for top in sys.argv[2:]:
 m=json.load(open(Path(sys.argv[1])/(top+'.json')))['modules'][top]
 ports=m['ports'];lines=['module '+top+'('+', '.join(ports)+');'];bits={};buf=[]
 for port,rec in ports.items():
  b=rec['bits'];n=len(b)
  lines.append(rec['direction']+' '+('' if n==1 else f'[{n-1}:0] ')+port+';')
  for j,net in enumerate(b):
   assert type(net)==int
   wire=port+(f'[{j}]' if n>1 else '')
   if net not in bits:bits[net]=wire
   else:
    assert rec['direction']=='output'
    buf.append(f'BUFx2_ASAP7_75t_R feed{len(buf)} (.A({bits[net]}),.Y({wire}));')
 cells=[i for i in m['cells'].values() if i['type']!='$scopeinfo']
 for v in cells:
  for nets in v['connections'].values():
   assert len(nets)==1 and isinstance(nets[0],int)
   b=nets[0]
   if b not in bits: bits[b]='n'+str(b);lines.append('wire '+bits[b]+';')
 for i,v in enumerate(cells):
  assert v['type'].endswith('_ASAP7_75t_R')
  lines.append(v['type']+f' u{i} ('+', '.join('.'+p+'('+bits[n[0]]+')' for p,n in v['connections'].items())+');')
 lines+=buf+['endmodule']
 print(top,len(cells),len(buf))
 Path('netlists/'+top+'.v').write_text('\n'.join(lines)+'\n')
