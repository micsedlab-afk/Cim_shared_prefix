"""Interleaved non-overlapping passages. Check exclusion against previous window hashes."""
from lowmem import *
def holdout():
 tok=Tokenizer.from_file(str(D/'tokenizer.json'))
 books={1661:'To Sherlock Holmes she',1228:'When on board H.M.S.'}
 for b,start in books.items():
  raw=(C/f'{b}.txt').read_text(encoding='utf-8-sig')
  ids=tok.encode(raw[raw.index(start):],add_special_tokens=False).ids
  for i in range(1,17,2):
   a=4096*i;seq=t.tensor(ids[a:a+P+S+1],dtype=t.long)
   assert len(seq)==P+S+1
   yield f'{b}_{i:02d}',seq
if __name__=='__main__':
 used=json.load(open('results/test.json'))
 begin=time.time();manifest=[]
 for name,seq in holdout():
  sha=hashlib.sha256(seq.numpy().tobytes()).hexdigest()
  for old in used:
   b,i=name.split('_');c,j=old['window'].split('_')
   assert b!=c or 4096*abs(int(i)-int(j))>P+S
   assert sha!=old['sha256']
  manifest.append(dict(window=name,sha256=sha))
  t.set_num_threads(1 if name in ('1228_01','1228_03','1228_05') else 3)
  if not (C/(name+'.pt')).exists():stream(name,seq)
  assert t.equal(seq,t.load(C/(name+'.pt'),weights_only=True)[0])
  print(name,time.time()-begin,flush=True)
 Path('rail/results/heldout.json').write_text(json.dumps(manifest,indent=2))
