"""Generate candidate signs, score each combination at calibration, then freeze."""
from data_joint import *
from ranges import controls
order=['orig','balance','weighted','random','random2']
arms=['base','fixed','retuned','pair','joint','random']
def mat(a,b,w):
 a=a.double();b=b.double()
 def term(c,d):
  return sum((c[:,i,:,None]*c[:,i,None,:])*(d.transpose(1,2)@(w[:,i,:,None]*d))for i in range(c.shape[1])).sum(0)
 return ((term(a,b.abs())+term(a.abs(),b))*.5).numpy()
def words(tag,g,a,b,keep,mult,exact,tail,v,truth,prev):
 p=t.cat([exact,tail],-1).double().softmax(-1)[:,:,:P]
 dist=(v.double().square().sum(-1)[:,None]+truth.double().square().sum(-1)[:,:,None]-2*truth.double()@v.double().transpose(1,2)).clamp_min(0)
 w=(mult.double()*p).square()*dist
 w[:,:,~keep]=0;assert w.sum()>0
 G=mat(a,b,w);s=dm.solve(G,93001+g)['balance']
 start=np.random.default_rng(93001+g).choice([-1.,1.],size=(32,64))
 z={k:prev[g,k]for k in ('orig','balance','random')}
 z['weighted']=t.tensor(s).float()
 z['random2']=t.tensor(start[2]*start[2,0]).float()
 assert t.equal(z['random'],t.tensor(start[1]*start[1,0]).float())
 return z,G
def fit_all(tag):
 now=time.time();prev=dm.masks(tag);pol=controls(tag);rr=[];gr=[];cert={};masks_out=[]
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in teacher(tag,True):
  n,m,_=a.shape;xp.M=m;keep=t.ones(P,dtype=t.bool);keep[ix]=False
  z,G=words(tag,g,a,b,keep,mult,exact,tail,v,truth,prev)
  cert[str(g)]=G
  val=t.cat([v,sv],1);pre=tail[:,None].expand(-1,len(fit.GG),-1,-1)
  best={};grid=[]
  for key in order:
   s=z[key];assert t.equal(a@b.transpose(-1,-2),(a*s)@(b*s).transpose(-1,-2))
   masks_out.append(dict(group=g,kind=key,word=dm.signword(s.numpy())))
   u,peak=xp.planes(a*s,b*s)
   losses=[]
   for F in fit.FG:
    code=xp.code(u,t.full((n,),F,dtype=t.double))
    factor=t.tensor([c*F/15 for c in fit.GG])
    score=code[:,None]*(mult[:,None]*factor[None,:,None,None])
    score[:,:,:,ix]=exact[:,None,:,ix]
    prob=t.cat((score,pre),3).softmax(-1)
    y=t.bmm(prob.reshape(n,-1,P+L),val).reshape(n,len(factor),m,64)
    losses.append((y-truth[:,None]).double().square().mean((0,2,3)).numpy())
   loss=np.stack(losses);assert np.isfinite(loss).all()
   i,j=np.unravel_index(loss.argmin(),loss.shape)
   best[key]=(float(loss[i,j]),float(fit.FG[i]),float(fit.GG[j]))
   grid.append(loss)
   gr.append(dict(group=g,kind=key,fs=best[key][1],gain=best[key][2],loss=best[key][0],peak=peak))
  assert best['orig'][1:]==pol[g,'orig'],(g,best['orig'],pol[g,'orig'])
  cert['L'+str(g)]=np.stack(grid)
  for arm,choices in zip(arms,[['orig'],['balance'],['balance'],order[:2],order[:3],['orig','random','random2']]):
   key=min(choices,key=lambda k:best[k][0])
   loss,F,gain=best[key]
   if arm=='fixed':
    F,gain=pol[g,'orig'];loss=grid[1][fit.FG.index(F),fit.GG.index(gain)]
   rr.append(dict(group=g,arm=arm,kind=key,word=dm.signword(z[key].numpy()),fs=F,gain=gain,loss=loss))
  if len(gr)%25==0:print(tag,g,round(time.time()-now,1),flush=True)
 cert['F']=np.array(fit.FG);cert['gain']=np.array(fit.GG)
 np.savez_compressed(CACHE/(tag+'_cal.npz'),**cert)
 save(tag+'_masks',masks_out);save(tag+'_min',gr);save(tag+'_policy',rr)
 print('done',tag,round(time.time()-now,1),flush=True)
if __name__=='__main__':fit_all(sys.argv[1])
