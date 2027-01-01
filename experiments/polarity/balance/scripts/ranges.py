"""Fit uniform 24 by 10 range/gain reference for SmolLM2. Do not retrain for masks."""
from design_mask import *
def controls(tag):
 if tag=='q':
  import intervene
  p=intervene.choose()
  return {(g,k):p[g,old][:2]for g in basis(tag)for k,old in [('orig','uniform'),('balance','uniform'),('short','jac'),('short_bal','jac'),('rdigital','rdigital')]}
 return {(int(i['group']),k):(float(i['fs']),1. if k=='rdigital' else float(i['gain']))for i in read('s_choice')for k in ['orig','balance','rdigital']}
def run():
 rr=[];winners=[];begin=time.time()
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in teacher('s',True):
  n,m,_=a.shape;xp.M=m
  u,peak=xp.planes(a,b)
  rows=[];val=t.cat((v,sv),1)
  for f in fit.FG:
   z=xp.code(u,t.full((n,),f,dtype=t.double))
   factor=t.tensor([c*f/15 for c in fit.GG])
   score=z[:,None]*(mult[:,None]*factor[None,:,None,None])
   score[:,:,:,ix]=exact[:,None,:,ix]
   prob=t.cat((score,tail[:,None].expand(-1,len(factor),-1,-1)),3).softmax(-1)
   y=t.bmm(prob.reshape(n,-1,P+L),val).reshape(n,len(factor),m,64)
   losses=(y-truth[:,None]).double().square().mean((0,2,3))
   for gain,loss in zip(fit.GG,losses):
    rows.append(dict(group=g,fs=f,gain=gain,mse=float(loss),peak=peak))
  assert len(rows)==240
  rr+=rows;winners.append(min(rows,key=lambda i:i['mse']))
  if g%10==0:print(g,round(time.time()-begin,1),flush=True)
 write('s_grid',rr);write('s_choice',winners)
if __name__=='__main__':run()
