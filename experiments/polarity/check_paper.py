"""Independent manuscript checks from released records. Python 3 standard library."""
from pathlib import Path
import math,csv,itertools,statistics,re,hashlib,json
D=Path('joint/results')
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def select(rows,**q):return [r for r in rows if all(r[k]==v for k,v in q.items())]
def total(rows,k):return math.fsum(float(x[k]) for x in rows)
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-12),(a,b)
def mean(rows,k):return total(rows,k)/len(rows)
def verify_release():
 files=json.load(open('GIT_FILES.json'))
 for f,d in files.items():
  b=Path(f).read_bytes()
  assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==d,f
 print(len(files),'repository objects verified')
def examples():
 c=json.load(open('response.json'))
 for k,f in [('fig16_csv_sha256','raw_fig16_nominal_points.csv'),('fig16_provenance_sha256','raw_fig16_digitization_provenance.json')]:
  assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==c[k]
 p=c['plane_mV'];assert [float(i['delta_vbl_mv'])for i in csv.DictReader(open('raw_fig16_nominal_points.csv'))]==p
 def u(n):
  i,k=divmod(7*n,16)
  return 7*(p[i]+(p[i+1]-p[i])*k/16)*192/670
 def raw(n,f):return math.floor(.5+u(n)*15/f)
 assert (raw(4,144.3),raw(2,144.3))==(20,9)
 assert min(max(raw(i,144.3),raw(7-i,144.3))for i in range(8))>15
 def safe(v):
  return {s for s in itertools.product((1,-1),repeat=4) if max(raw(sum(x*y==z for x,y in zip(s,v)),96)for z in (1,-1))<=15}
 a,b=safe([1]*4),safe([-1,1,1,1])
 assert len(a)==len(b)==6 and not a&b
 print('Response provenance, raw codes, forced case and strict shared-word gap verified')
def report():
 txt=Path('manuscript/results.tex').read_text();tab=Path('manuscript/measurements.tex').read_text()
 def flat(z):return re.sub(r'\s','',z)
 panels=read('panels')
 allclips=0
 for t,N,removed,added,common,forced,jointF,clipX,clipY,nlower in [
  ('q',9175040,255938,90585,493234,230931,233370,639955,667192,[24,24,24,13,17,11]),
  ('s',7372800,301486,145829,548003,277702,399500,758949,977786,[24,24,4,10,9,14])]:
  local=read(t+'_local');bnd=read(t+'_bounds');targets=read(t+'_targets')
  b=select(local,arm='base');f=select(local,arm='fixed')
  assert total(b,'rows')==total(f,'rows')==N
  assert total(b,'clips')==removed+common and total(f,'clips')==added+common
  for a,h in [('base',forced),('joint',jointF)]:assert total(select(bnd,arm=a),'mid')==h
  xy=read(t+'_transitions')
  for name,k in [('removed',removed),('added',added),('common',common)]:
   assert total(xy,name)==k
  massratio=(mean(xy,'added_mass')/added)/(mean(xy,'removed_mass')/removed)
  if t=='s':assert round(massratio,2)==3.06
  ratios=[100*forced/total(b,'clips'),100*(1-total(f,'clips')/total(b,'clips')),100*(1-total(f,'score')/total(b,'score')),100*(removed-added)/(total(b,'clips')-forced)]
  assert [round(x,2)for x in ratios]==({'q':[30.82,22.07,9.35,31.91],'s':[32.69,18.32,22.34,27.22]})[t]
  for arm in ['base','fixed','retuned','pair','joint','random','rdigital','dense']:
   x=select(local,arm=arm);y=select(targets,arm=arm)
   assert len(y)==128
   cells=([f"{100*total(x,'clips')/N:.3f}",f"{100*mean(x,'mass'):.3f}",f"{total(x,'score')/N:.4f}",f"{1e6*mean(x,'mse'):.1f}"]if x else ['---']*4)
   cells+=[f"{mean(y,k):.5f}"for k in ('kl','nll')]
   assert '&'.join(cells) in flat(tab),cells
  for k,scale,prec in [('mse',1e6,2),('kl',1e3,3)]:
   x,=select(read('effects'),model=t,metric=k,arm='joint',ref='base')
   c,l,h=[format(scale*float(x[i]),'.'+str(prec)+'f')for i in ['diff','lo','hi']]
   assert '['+l+','+h+']' in txt and '$'+c+'$' in txt
   assert float(l)<0<float(h)
  swaps=read(t+'_factorial')
  assert total(select(swaps,mask='joint',scale='base'),'clips')==clipX
  assert total(select(swaps,mask='joint',scale='joint'),'clips')==clipY
  delta=clipY-clipX
  print(t,'Balanced relative changes and lower bound',ratios,'range contribution',delta,'forced',jointF-forced,'other',delta-(jointF-forced))
  for mask,scale in itertools.product(['base','joint'],repeat=2):
   g=select(swaps,mask=mask,scale=scale)
   assert f"{100*total(g,'clips')/N:.3f}&{1e6*mean(g,'mse'):.1f}" in flat(txt)
  ks='clip score mass mse kl nll'.split()
  seen=[0]*6
  for panel in ['initial','followup','current']:
   z=select(panels,model=t,panel=panel)
   assert len(z)==6
   vals=[int(select(z,metric=k)[0]['lower'])for k in ks]
   assert '&'.join(map(str,vals)) in flat(txt)
   seen=[a+b for a,b in zip(seen,vals)]
   allclips+=int(z[0]['scores'])
  assert seen==nlower
  print(t,'Balanced at fixed range, lower among 24 titles',seen)
 assert allclips==58818560
 print('Numerical tables and examples checked')
if __name__=='__main__':verify_release();examples();report()
