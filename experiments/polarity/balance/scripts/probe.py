"""Prespecified all-three-criteria gate, then a second panel with frozen masks."""
from decoder import *
from probe_inputs import passages
def trial(tag,fit_mode):
 ms=masks(tag);pol=controls(tag);rr=[];now=time.time()
 rules={} if fit_mode else {int(x['group']):int(x['use'])for x in read(tag+'_gate')}
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in teacher(tag,fit_mode,None if fit_mode else passages(tag)):
  n,m,_=a.shape;xp.M=m
  active=t.ones(P,dtype=t.bool);active[ix]=False
  f,gain=pol[g,'orig'];results={}
  ref=t.cat([exact,tail],-1).softmax(-1)[:,:,:P].double()
  for arm in ['orig','balance']:
   s=ms[g,arm]
   assert t.equal(a@b.transpose(-1,-2),(a*s)@(b*s).transpose(-1,-2))
   raw,pk=xp.planes(a*s,b*s)
   clips=((raw.double()*(15./f)+.5).floor()>15).any(1)&active
   score=xp.code(raw,t.full((n,),f,dtype=t.double))*(mult*(f*gain/15))
   score[:,:,ix]=exact[:,:,ix]
   result=xp.att(score,v,tail,sv)
   results[arm]=dict(clips=clips.sum((1,2)),mass=(clips*ref).sum((1,2))/m,mse=(result-truth).double().square().mean((1,2)),score=(score-exact).double().square().sum((1,2)))
  if fit_mode:
   r={u+'_'+k:float(vals[k].double().mean())for u,vals in results.items()for k in ('clips','mass','mse')}
   use=int(all(r['balance_'+k]<r['orig_'+k]for k in ('clips','mass','mse')))
   rr.append(dict(group=g,use=use,rows=m*int(active.sum()),**r))
  else:
   results['gate']=results['balance' if rules[g] else 'orig']
   for u,vals in results.items():
    for i,name in enumerate(names):
     rr.append(dict(window=name,group=g,arm=u,rows=m*int(active.sum()),**{k:float(z[i])for k,z in vals.items()}))
 write(tag+('_gate' if fit_mode else '_probe_local'),rr)
 print(tag,'fit' if fit_mode else 'test',len(rr),sum(int(r.get('use',0))for r in rr),round(time.time()-now,1),flush=True)
def decode_probe(tag):
 t.set_num_threads(1);load(tag);weights=basis(tag);post=masks(tag);pol=controls(tag)
 for x in read(tag+'_gate'):
  g=int(x['group']);pol[g,'gate']=pol[g,'orig'];post[g,'gate']=post[g,'balance' if int(x['use'])else 'orig']
 a=[];b=[];begin=time.time()
 for n,s in passages(tag):
  path=B/('probe_'+n+'.json')
  if not path.exists():
   pair=test(tag,n,s,pol,weights,post,True)
   path.with_suffix('.tmp').write_text(json.dumps(pair));path.with_suffix('.tmp').replace(path)
  rows,diag=json.loads(path.read_text());a+=rows;b+=diag
  print(n,round(time.time()-begin,1),sum(i['clip']+i['coeff']for i in diag),flush=True)
 write(tag+'_probe_targets',a);write(tag+'_probe_diag',b)
if __name__=='__main__':
 tag=sys.argv[1]
 if sys.argv[2]=='fit':trial(tag,True)
 else:trial(tag,False);decode_probe(tag)
