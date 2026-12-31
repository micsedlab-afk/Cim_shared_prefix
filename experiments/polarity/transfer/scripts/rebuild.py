"""Generate the three-thread development caches in a new checkout."""
from intervene import folder,holdout,Path
import lowmem
from model import t
if __name__=='__main__':
 assert t.get_num_threads()==3
 for name,seq in holdout():
  lowmem.C=folder(name)
  lowmem.C.mkdir(exist_ok=True,parents=True)
  lowmem.stream(name,seq)
  print(name,flush=True)
