"""Fresh titles, one independently tokenized passage per book and model."""
from design_mask import *
import lowmem
ids=[1400,174,158,768,219,28054,2707,25344]
def passages(tag):
 tok=sm.Tokenizer.from_file(str((qm.D if tag=='q' else sm.SM)/'tokenizer.json'))
 for book in ids:
  raw=(corpus.B/f'{book}.txt').read_text(encoding='utf-8-sig')
  body=raw[raw.index('*** START OF'):].split('\n',1)[1].split('*** END OF')[0]
  seq=t.tensor(tok.encode(body,add_special_tokens=False).ids[12288:12288+P+L+1])
  assert len(seq)==P+L+1
  yield f'{tag}{book}_03',seq
def main(tag):
 lowmem.C=B;rr=[];start=time.time()
 if tag=='s':sm.load()
 for name,s in passages(tag):
  dest=B/(name+'.pt')
  if not dest.exists():
   if tag=='q':lowmem.stream(name,s)
   else:
    x,k,v=sm.forward(s[:P]);assert t.isfinite(x).all()
    t.save((s,k,v),dest.with_suffix('.tmp'));dest.with_suffix('.tmp').replace(dest)
  a,k,v=t.load(dest,weights_only=True);assert t.equal(s,a)
  rr.append(dict(window=name,token=sm.sha(s),K=sm.sha(k),V=sm.sha(v)))
  print(name,round(time.time()-start,1),flush=True)
 write(tag+'_probe_inputs',rr)
if __name__=='__main__':main(sys.argv[1])
