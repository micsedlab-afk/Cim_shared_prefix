from model import *
def panel():
 tok=Tokenizer.from_file(str(D/'tokenizer.json'))
 books={1661:'To Sherlock Holmes she',1228:'When on board H.M.S.'}
 for i in range(2,18,2):
  for b,start in books.items():
   r=(C/f'{b}.txt').read_text(encoding='utf-8-sig')
   ids=tok.encode(r[r.index(start):],add_special_tokens=False).ids
   a=4096*i;seq=t.tensor(ids[a:a+P+S+1],dtype=t.long)
   assert len(seq)==P+S+1,(b,i,len(ids))
   yield f'{b}_{i:02d}',seq
if __name__=='__main__':
 load();begin=time.time();manifest=[]
 for name,seq in panel():
  if not (C/(name+'.pt')).exists():prep(name,seq)
  manifest.append(dict(window=name,sha256=hashlib.sha256(seq.numpy().tobytes()).hexdigest()))
  print(name,time.time()-begin,flush=True)
 (R/'panel.json').write_text(json.dumps(manifest,indent=2))
