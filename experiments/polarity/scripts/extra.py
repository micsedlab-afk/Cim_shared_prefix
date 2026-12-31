"""Exploratory controls at frozen full scales and with equal calibration trial counts.
The first three candidates in the identity-only grid are the original three.
"""
from fit import *
from safetensors import safe_open
import csv
def grid96(g):
 grid=ranges(g)
 # One half of the interval gets 48 bins, the other gets 47.
 for n,lo,hi in [(48,grid[1],grid[0]),(47,grid[0],grid[2])]:
  grid.extend(round(x,1) for x in np.linspace(lo,hi,n+1)[1:-1])
 assert len(set(grid))==len(grid)==96
 return grid
def layer(f,j):
 w.clear()
 for n in f.keys():
  if n.startswith('model.layers.'+str(j)+'.'):w[n.removeprefix('model.')]=f.get_tensor(n).float()
def grid_fit():
 start=time.time()
 names=[];seqs=[];KK=[];VV=[]
 for _,name,seq in windows():
  if int(name[-2:])%8 not in ([4,5,6,7] if name.startswith('1342') else [0,1,2,3]):continue
  ids,k,v=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(seq,ids)
  names.append(name);seqs.append(seq);KK.append(k);VV.append(v)
 assert len(names)==8
 out=[]
 with safe_open(str(D/'model.safetensors'),framework='pt')as f:
  x=t.stack([t.cat([f.get_slice('model.embed_tokens.weight')[int(y):int(y)+1].float()for y in s[P:P+16]])for s in seqs])
  for j in range(24):
   layer(f,j)
   xp.M=M
   q,k,v,su,sv=inputs(x,j,KK[0][j],VV[0][j])
   k=t.cat([z[j]for z in KK]).float();v=t.cat([z[j]for z in VV]).float()
   d=dense(q,k,v,su,sv)
   for h in range(2):
    g=2*j+h
    if g in H7:continue
    ix=slots('h7',g)
    qa,sq=quant(q[h::2,::8]);kb,sk=quant(k[h::2])
    xp.M=14
    u,pk=planes(qa,kb)
    tail=su[h::2,::8];edge=q[h::2,::8]@k[h::2][:,ix].transpose(-1,-2)/8
    costs=[]
    for f0 in grid96(g):
     z=code(u,t.full((len(u),),f0,dtype=t.double))
     logits=z*(sq[:,:,None]*sk[:,None,:]*(f0/120))
     logits[:,:,ix]=edge
     y=att(logits,v[h::2],tail,sv[h::2])
     costs.append((y-d[h::2,::8]).square().mean((1,2)).double().mean().item())
    for i,(r,c) in enumerate(zip(grid96(g),costs)):out.append(dict(group=g,trial=i,fs=r,mse=c))
   x=finish(x,d.view(8,14,16,64),j)
   print(j,round(time.time()-start,1),flush=True)
   w.clear()
 save('range_grid',out)
if __name__=='__main__':grid_fit()
