"""Orthogonal mixing control. This is a post-RoPE Q/K ablation, not a full quantized network."""
from stress import *
H=t.ones(1,1)
for _ in range(6):H=t.kron(H,t.tensor([[1.,1.],[1.,-1.]]))
H/=8
assert t.equal(H@H.T,t.eye(64))
def transform(group,ms,fs,q,k,v,tail,sv,target):
 # All arithmetic before quantization respects the inner product.
 s=signs()[ms,None]
 qq=(q*s)@H;kk=(k*s)@H
 xp.M=len(q)
 a,sq=quant(qq);b,sk=quant(kk)
 u,pk=planes(a,b)
 ix=slots('h7',group)
 edge=q@k[ix].T/8
 loss=[]
 for full in fs:
  z=code(u,t.full((len(ms),),full,dtype=t.double))
  logits=z*(sq[:,:,None]*sk[:,None,:]*(full/120))
  logits[:,:,ix]=edge
  y=att(logits,v,tail.expand(len(ms),-1,-1),sv)
  loss.append((y-target).square().mean((1,2)).numpy())
 return np.stack(loss,1),pk
def batchfit():
 x=[];kk=[];vv=[]
 for _,name,seq in windows():
  if int(name[-2:])%8 not in ([4,5,6,7] if name.startswith('1342') else [0,1,2,3]):continue
  ids,k,v=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(seq,ids)
  x.append(seq[P:P+16]);kk.append(k);vv.append(v)
 assert len(x)==8
 loss=np.zeros((48,8,12));peak=0;begin=time.time()
 with safe_open(str(D/'model.safetensors'),framework='pt')as f:
  x=t.stack([t.cat([f.get_slice('model.embed_tokens.weight')[int(y):int(y)+1].float()for y in s])for s in x])
  for j in range(24):
   layer(f,j)
   for i in range(8):
    xp.M=M
    q,k,v,su,sv=inputs(x[i:i+1],j,kk[i][j],vv[i][j]);d=dense(q,k,v,su,sv)
    for h in range(2):
     g=2*j+h
     if g in H7:continue
     err,pk=transform(g,list(range(8)),grid,q[h,::8],k[h],v[h],su[h,::8],sv[h],d[h,::8])
     peak=max(peak,pk);loss[g]+=err/8
    x[i:i+1]=finish(x[i:i+1],d.view(1,14,16,64),j)
   w.clear()
   print(j,round(time.time()-begin,1),peak,flush=True)
 save('rotation_grid',[dict(group=g,mask=m,fs=f0,mse=loss[g,m,r])for g in range(48)if g not in H7 for m in range(8)for r,f0 in enumerate(grid)])
def test(names,kind):
 ids=[];KK=[];VV=[]
 for n in names:
  while not (C/(n+'.pt')).exists():
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError(n)
   time.sleep(2)
  seq,ks,vs=t.load(C/(n+'.pt'),weights_only=True)
  ids.append(int(seq[P]));KK.append(ks);VV.append(vs)
 rr=[]
 rows=list(csv.DictReader(open('results/rotation_grid.csv')))
 policy={g:min((r for r in rows if int(r['group'])==g),key=lambda x:float(x['mse'])) for g in range(48)if g not in H7}
 with safe_open(str(D/'model.safetensors'),framework='pt') as f:
  x=t.stack([f.get_slice('model.embed_tokens.weight')[i:i+1].float() for i in ids])
  for j in range(24):
   layer(f,j);qq,ky,vy=project(x,j,P);nxt=[]
   for ix,name in enumerate(names):
    K=KK[ix][j].float();V=VV[ix][j].float()
    q=qq[ix].reshape(2,7,64);su=q@ky[ix].float().transpose(1,2)/8;sv=vy[ix].float()
    d=att(q@K.transpose(1,2)/8,V,su,sv);nxt.append(d)
    for h in range(2):
     g=2*j+h
     if g in H7:continue
     m=int(policy[g]['mask']);fs=float(policy[g]['fs'])
     a,pk=transform(g,[m],[fs],q[h],K[h],V[h],su[h],sv[h],d[h])
     rr.append(dict(panel=kind,window=name,group=g,mask=m,fs=fs,mse=float(a[0,0]),peak=pk))
   x=finish(x,t.stack(nxt).reshape(len(ids),14,1,64),j)
   w.clear()
 return rr
if __name__=='__main__':
 if os.getenv('REFIT_ROTATION') or not (R/'rotation_grid.csv').exists():batchfit()
 out=[]
 for kind,items in [('prior',list(later())),('new',list(panel()))]:
  for i in (0,4,8,12):
   names=[n for n,_ in items[i:i+4]]
   out+=test(names,kind);save('rotation_test',out);print(names[0],len(out),flush=True)
