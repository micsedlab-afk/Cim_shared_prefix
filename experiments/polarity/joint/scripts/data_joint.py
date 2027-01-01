"""Fresh text panel, fixed split, identical titles across model-specific tokenizers."""
import design_mask as dm
from design_mask import *
import lowmem
OUT=Path('joint/results');CACHE=Path('joint/build')
ids=[161,766,1727,1268,829,730,2852,135]
def save(filename,rs):
 with (OUT/(filename+'.csv')).open('w',newline='')as f:
  c=sm.csv.DictWriter(f,fieldnames=rs[0],lineterminator='\n');c.writeheader();c.writerows(rs)
def table(filename):return list(sm.csv.DictReader((OUT/(filename+'.csv')).open()))
def passages(tag):
 tok=sm.Tokenizer.from_file(str((qm.D if tag=='q' else sm.SM)/'tokenizer.json'))
 for book in ids:
  raw=(CACHE/f'{book}.txt').read_text(encoding='utf-8-sig')
  body=raw[raw.index('*** START OF'):].split('\n',1)[1].split('*** END OF')[0]
  seq=t.tensor(tok.encode(body,add_special_tokens=False).ids[12288:12288+P+L+1])
  assert len(seq)==P+L+1
  yield f'{tag}{book}_03',seq
def main(tag):
 lowmem.C=CACHE;rr=[];start=time.time()
 if tag=='s':sm.load()
 for name,s in passages(tag):
  dest=CACHE/(name+'.pt')
  if not dest.exists():
   if tag=='q':lowmem.stream(name,s)
   else:
    x,k,v=sm.forward(s[:P]);assert t.isfinite(x).all()
    t.save((s,k,v),dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
  a,k,v=t.load(dest,weights_only=True);assert t.equal(s,a)
  rr.append(dict(window=name,token=sm.sha(s),K=sm.sha(k),V=sm.sha(v)))
  print(name,round(time.time()-start,1),flush=True)
 save(tag+'_inputs',rr)
if __name__=='__main__':main(sys.argv[1])
