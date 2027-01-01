"""Independent array-level arithmetic from shared dense tensors. No production ADC code for reference."""
from inputs_policy import *
import json,itertools,ctypes
from envelope import classify
import envelope
def curve(d):
 knots=np.array(json.loads(Path('response.json').read_text())['plane_mV'])
 knots[1:]+=4.2*d
 return np.interp(np.arange(449),np.arange(0,241,16),knots/(670/192))
def numpy_codes(a,b,s,fn):
 # Direct dot products, integer branch counts and NumPy scalar LUT interpolation.
 aa=a.astype('i')*s.astype('i');bb=b.astype('i')*s.astype('i')
 raw=[]
 for u,v in itertools.product((1,-1),repeat=2):
  pos=np.maximum(aa*u,0);mag=np.maximum(bb*v,0)
  counts=[pos@(((mag>>j)&1).swapaxes(1,2))for j in range(3)]
  assert max(c.max()for c in counts)<=240
  raw.append(sum(fn[c]*(1<<j)for j,c in enumerate(counts)).astype('f'))
 return np.stack(raw,1)
def sparse():
 rng=np.random.default_rng(11611);dim=11;n=160
 signs=np.array([[1]+list(z) for z in itertools.product([1,-1],repeat=dim-1)],'i')
 count=0;results=[];original=xp.plane.clone()
 for bump,off,lib in [(-1,-.5,'low'),(-1,0,'mid'),(0,0,'mid'),(1,0,'mid'),(1,.5,'high')]:
  lut=curve(bump);xp.plane.copy_(t.tensor(lut))
  envelope.lib=ctypes.CDLL(str(CACHE/(lib+'.so')))
  hist=np.zeros(4,dtype=int)
  for trial in range(8):
   a=np.zeros((1,1,64),'i');b=np.zeros((1,n,64),'i')
   a[0,0,:dim]=rng.integers(1,8,dim)*rng.choice([-1,1],dim)
   b[0,:,:dim]=rng.integers(1,8,(n,dim))*rng.choice([-1,1],(n,dim))
   if trial%3==0:b[0,:60,:dim]=abs(b[0,:60,:dim])*np.sign(a[0,0,:dim])
   if trial==1:a[0,0,:dim]=7;b[0,:20,:dim]=7
   fs=[96.,120.,160.,194.][trial%4]
   aa=t.tensor(a).float();bb=t.tensor(b).float();keep=t.ones(n,dtype=t.bool)
   got,_=classify(aa,bb,keep,fs);slow,_=classify(aa,bb,keep,fs,0)
   assert t.equal(got,slow)
   anyover=np.zeros((len(signs),n),bool)
   for us,vs in itertools.product((1,-1),repeat=2):
    # A sign on both operands sends a channel to one branch within its parity.
    q=np.maximum(us*signs*a[0,0,:dim],0);k=b[0,:,:dim]
    kk=np.where(k*a[0,0,:dim]*us*vs>0,abs(k),0)
    z=sum((1<<j)*lut[q@(((kk>>j)&1).T)]for j in range(3))
    anyover|=np.floor(z.astype('f').astype('d')*(15./fs)+off+.5)>15
   want=np.where(~anyover.any(0),0,np.where(anyover.all(0),3,np.where(anyover[0],2,1)))
   assert np.array_equal(want,got.numpy().ravel())
   count+=anyover.size;hist+=np.bincount(want,minlength=4)
  assert all(hist>0)
  results.append(dict(bump=bump,offset=off,assignments=len(signs)*n*8,**{'label'+str(i):int(x)for i,x in enumerate(hist)}))
 xp.plane.copy_(original);save('enumeration',results);print('sparse PASS',count,flush=True)
def validate(tag):
 group=6 if tag=='q'else 15
 rec=[];matrices=np.load(CACHE/(tag+'_cal.npz'));pol,post=policies(tag)
 for train in [True,False]:
  for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in (teacher(tag,True)if train else evaluation(tag)):
   if g!=group:continue
   n,m,_=a.shape;xp.M=m
   active=np.ones(P,bool);active[ix]=False
   A,B=a.numpy(),b.numpy()
   if train:
    base=t.cat([exact,tail],-1).numpy().astype('d')
    u=np.exp(base-base.max(-1,keepdims=True));p=(u/u.sum(-1,keepdims=True))[:,:,:P]
    G=np.zeros((64,64))
    for j in range(n):
     for i in range(m):
      x=A[j,i].astype('d');y=B[j,active].astype('d')
      d2=np.sum((v[j,active].numpy().astype('d')-truth[j,i].numpy())**2,axis=1)
      w=(mult[j,i,active].numpy()*p[j,i,active])**2*d2
      for z in [x*abs(y),abs(x)*y]:G+=.5*((z.T*w)@z)
    rel=np.linalg.norm(G-matrices[str(g)])/np.linalg.norm(G)
    assert rel<1e-10
   rows=table(tag+'_local')if not train else []
   for arm in arms:
    F,gain=pol[g,arm];s=post[g,arm]
    raw=numpy_codes(A,B,s.numpy(),curve(0))
    assert np.array_equal(raw,xp.planes(a*s,b*s)[0].numpy())
    r=np.floor(raw.astype('d')*(15./F)+.5)
    clips=(r>15).any(1)[:,:,active].sum((1,2))
    z=np.einsum('nkij,k->nij',r.clip(max=15),np.array([1,-1,-1,1]))
    assert np.array_equal(z,xp.code(t.tensor(raw),t.full((n,),F,dtype=t.double)).numpy())
    score=z.astype('f')*(mult.numpy()*np.float32(F*gain/15));score[:,:,ix]=exact.numpy()[:,:,ix]
    ss=np.concatenate([score,tail.numpy()],-1).astype('d')
    h=np.exp(ss-ss.max(-1,keepdims=True));out=(h/h.sum(-1,keepdims=True))@np.concatenate([v.numpy(),sv.numpy()],1).astype('d')
    err=((out-truth.numpy())**2).mean((1,2))
    if train:
     loss=float(next(x['loss'] for x in table(tag+'_policy') if x['arm']==arm and int(x['group'])==g))
     diff=abs(err.mean()-loss)
    else:
     r0={x['window']:x for x in rows if x['arm']==arm and int(x['group'])==g}
     assert all(int(r0[w]['clips'])==clips[j]for j,w in enumerate(names))
     diff=max(abs(err[j]-float(r0[w]['mse']))for j,w in enumerate(names))
    assert diff<1e-6,(arm,diff)
    rec.append(dict(group=g,split='fit'if train else 'test',arm=arm,n_codes=raw.size,gram_relative=rel if train else '',max_output_mse_diff=diff))
   break
 assert len(rec)==12
 save(tag+'_independent',rec);print(tag,'PASS',sum(x['n_codes']for x in rec),max(x['max_output_mse_diff']for x in rec),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='sparse':sparse()
 else:validate(sys.argv[1])
