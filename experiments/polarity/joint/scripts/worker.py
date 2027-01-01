"""Optional independent worker. Cache completed decoder books atomically."""
from decoder_joint import *
import os
tag=sys.argv[1]
load(tag);weights=basis(tag);pol,post=policies(tag)
for n,s in reversed(list(passages(tag))):
 if n not in sys.argv[2:]:continue
 path=CACHE/('dec_'+n+'.json')
 if path.exists():continue
 result=test(tag,n,s,pol,weights,post)
 temp=path.with_suffix('.secondary')
 temp.write_text(json.dumps(result))
 if not path.exists():os.link(temp,path)
 else:assert temp.read_bytes()==path.read_bytes()
 temp.unlink();print(n,flush=True)
