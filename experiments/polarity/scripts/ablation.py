"""First continuation position. Decompose attention-output errors at fixed teacher states."""
from rotation import *
def split(names,kind,pol):
 ids=[];KK=[];VV=[]
 for n in names:
  while not (C/(n+'.pt')).exists():
   if not os.getenv('WAIT_PREFILL'):raise FileNotFoundError(n)
   time.sleep(2)
  seq,ks,vs=t.load(C/(n+'.pt'),weights_only=True)
  ids.append(int(seq[P]));KK.append(ks);VV.append(vs)
 rr=[]
 rows=list(csv.DictReader(open('results/rotation_grid.csv')))
 policy={g:min((r for r in rows if int(r['group'])==g),key=lambda x:float(x['mse'])) for g in pol}
 with safe_open(str(D/'model.safetensors'),framework='pt') as f:
  x=t.stack([f.get_slice('model.embed_tokens.weight')[i:i+1].float() for i in ids])
  xp.M=7
  for j in range(24):
   layer(f,j);qq,ky,vy=project(x,j,P);nxt=[]
   for ix,name in enumerate(names):
    K=KK[ix][j].float();V=VV[ix][j].float()
    q=qq[ix].reshape(2,7,64);su=q@ky[ix].float().transpose(1,2)/8;sv=vy[ix].float()
    dense_score=q@K.transpose(1,2)/8;d=att(dense_score,V,su,sv);nxt.append(d)
    for h in range(2):
     g=2*j+h
     if g in H7:continue
     m=int(policy[g]['mask']);fs=float(policy[g]['fs'])
     cfg={a:pol[g][a] for a in ('scale','joint','fine')}
     cfg.update(aligned=(0,fs),rotate=(m,fs))
     aff=signs()[[r[0]for r in cfg.values()],None]
     bounds=t.tensor([r[1]for r in cfg.values()],dtype=t.double)
     xq=q[h]*aff;xk=K[h]*aff
     xq[-1]=xq[-1]@H;xk[-1]=xk[-1]@H
     a,sq=quant(xq);b,sk=quant(xk)
     dot=a@b.transpose(1,2)
     assert t.equal(dot[:-1],dot[0].expand(4,-1,-1))
     u,pk=planes(a,b)
     z=code(u,bounds)
     # Count rounded codes above the 4-bit rail, excluding protected rows.
     active=t.ones(P,dtype=t.bool);active[slots('h7',g)]=False
     raw=(u.double()*(15./bounds)[:,None,None,None]+.5).floor()
     sat=(raw>15).any(1)[:,:,active].sum((1,2))
     # Apply the same pre-trained sign-only mask after operand rounding in both bases.
     flip=signs()[pol[g]['sign'][0]]
     assert t.equal((a*flip)@(b*flip).transpose(1,2),dot)
     uf,_=planes(a*flip,b*flip)
     zf=code(uf,bounds)
     gap=(zf-z).abs()[:,:,active]
     truth=dot[:,:,active];actual=z[:,:,active]
     nz=(truth!=0)
     s=sq[:,:,None]*sk[:,None,:]
     both=t.cat((dot*s/8,z*s*(bounds.float()/120)[:,None,None]))
     keep=slots('h7',g);both[:,:,keep]=dense_score[h][:,keep]
     ideal,adc=att(both,V[h],su[h].expand(len(both),-1,-1),sv[h]).double().chunk(2)
     e=ideal-d[h];f2=adc-ideal
     mat=t.stack([v.mean((1,2))for v in [e*e,f2*f2,2*e*f2,(e+f2)**2]],1).numpy()
     for o,(arm,vals) in enumerate(zip(cfg,mat)):
      rr.append(dict(panel=kind,window=name,group=g,arm=arm,quant=vals[0],converter=vals[1],cross=vals[2],mse=vals[3],total=gap[o].numel(),saturated=int(sat[o]),changed=int((gap[o]>0).sum()),beyond2=int((gap[o]>2).sum()),max_delta=int(gap[o].max()),nonzero=int(nz[o].sum()),erased=int((nz[o] & (actual[o]==0)).sum()),zero=int((actual[o]==0).sum()),opposite=int((truth[o]*actual[o]<0).sum())))
   x=finish(x,t.stack(nxt).reshape(len(ids),14,1,64),j)
   w.clear()
 return rr
if __name__=='__main__':
 pol=make_choices();out=[]
 for kind,items in [('prior',list(later())),('new',list(panel()))]:
  for i in (0,4,8,12):
   names=[n for n,_ in items[i:i+4]]
   out+=split(names,kind,pol);save('ablation_pending',out);print(names[0],len(out),flush=True)
 (R/'ablation_pending.csv').replace(R/'ablation.csv')
