"""Fixed Gutenberg samples for out-of-book testing. Run from experiments/polarity."""
import lowmem
from model import t,Tokenizer,C,D,S,P,hashlib,time,Path,sys
BOOKS=[84,98,1260,345,76,205,1232,3207]
B=Path('transfer/build');R=Path('transfer/results')
def items():
 tok=Tokenizer.from_file(str(D/'tokenizer.json'))
 for book in BOOKS:
  raw=(B/f'{book}.txt').read_text(encoding='utf-8-sig')
  body=raw[raw.index('*** START OF'):].split('\n',1)[1].split('*** END OF')[0]
  ids=tok.encode(body,add_special_tokens=False).ids
  for i in [3,6]:
   a=4096*i;seq=t.tensor(ids[a:a+P+S+1],dtype=t.long)
   assert len(seq)==P+S+1,(book,len(ids))
   yield f'x{book}_{i:02}',seq
def sha(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
if __name__=='__main__':
 assert t.get_num_threads()==3
 lowmem.C=B
 start=time.time()
 count=int(sys.argv[2]) if len(sys.argv)>2 else 1
 idx=int(sys.argv[1]) if count>1 else 0
 for i,(name,seq) in enumerate(items()):
  if i%count!=idx:continue
  if not (B/(name+'.pt')).exists():lowmem.stream(name,seq)
  ids,k,v=t.load(B/(name+'.pt'),weights_only=True)
  assert t.equal(seq,ids)
  print(name,round(time.time()-start,1),sha(ids),sha(k),sha(v),flush=True)
