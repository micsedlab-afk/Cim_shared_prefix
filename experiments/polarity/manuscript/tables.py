import os,csv
from pathlib import Path
src=Path(os.environ.get('RESULTS','../joint/results'))
rows=list(csv.DictReader(open(src/'summary.csv')))
out=[]
for t,label in zip('qs',['Qwen2.5-0.5B','SmolLM2-135M']):
 if t=='s':out.append(r'\midrule')
 for arm in ['base','fixed','retuned','pair','joint','random','rdigital','dense']:
  x,=[r for r in rows if r['model']==t and r['arm']==arm]
  y=[label if arm=='base' else '',{'base':'Identity','fixed':'Balanced','retuned':'Refit','rdigital':'Digital hybrid','dense':'Dense'}.get(arm,arm.title())]
  for k,s,d in [('clip',100,3),('mass',100,3),('score',1,4),('mse',1e6,1),('kl',1,5),('nll',1,5)]:
   y.append(f"{float(x[k])*s:.{d}f}" if x[k]!=''else '---')
  out.append(' & '.join(y)+r' \\')
Path('measurements.tex').write_text('\n'.join(out)+'\n')
