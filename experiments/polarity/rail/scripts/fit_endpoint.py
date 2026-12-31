"""Fit uniform and corrected decoders under matched budgets. Run from the polarity root."""
from rotation import *
ROOT=Path('rail');OUT=ROOT/'results';CACHE=ROOT/'build'
for p in (CACHE,OUT):p.mkdir(exist_ok=True,parents=True)
# Twelve full-scale anchors, interleaved with twelve extra uniform candidates.
F=[96.,108.,120.,132.,144.3,156.,168.,187.65,200.,224.,256.,288.]
FG=sorted(F+[102.,114.,126.,138.,150.,162.,177.,194.,212.,240.,272.,280.])
G=[.94,1.,1.06,1.12]
GG=[.94,.96,.98,1.,1.02,1.04,1.06,1.08,1.10,1.12]
groups=sorted(set(range(48))-H7)
def frozen():
 rows=list(csv.DictReader(open('results/rotation_grid.csv')))
 return {g:min((r for r in rows if int(r['group'])==g),key=lambda x:float(x['mse'])) for g in groups}
def write(n,r):
 with (OUT/(n+'.csv')).open('w')as f:
  x=csv.DictWriter(f,fieldnames=r[0]);x.writeheader();x.writerows(r)
def read(n):return list(csv.DictReader((OUT/(n+'.csv')).open()))
def calibrate():
 for _,name,s in windows():
  if (name.startswith('1342')and int(name[-2:])<16) or (name.startswith('2701') and int(name[-2:])<12):yield name,s
def cache(batch,setting):
 ids=[];kk=[];vv=[]
 for name,s in batch:
  ids0,K,V=t.load(C/(name+'.pt'),weights_only=True);assert t.equal(s,ids0)
  ids.append(s[P:P+16]);kk.append(K);vv.append(V)
 with safe_open(str(D/'model.safetensors'),framework='pt')as f:
  x=t.stack([f.get_slice('model.embed_tokens.weight')[int(y):int(y)+1].float()for seq in ids for y in seq]).view(len(ids),16,-1)
  for j in range(24):
   layer(f,j);xp.M=M
   q,k,v,su,sv=inputs(x,j,kk[0][j],vv[0][j]);k=t.cat([z[j]for z in kk]).float();v=t.cat([z[j]for z in vv]).float()
   d=dense(q,k,v,su,sv)
   for h in range(2):
    g=2*j+h
    if g in H7:continue
    ix=slots('h7',g);s=signs()[int(setting[g]['mask'])]
    qh=q[h::2,::8];kh=k[h::2];vh=v[h::2]
    xp.M=14
    a,sq=quant((qh*s)@H);b,sk=quant((kh*s)@H)
    u,peak=planes(a,b)
    mult=sq[:,:,None]*sk[:,None,:]/8
    exact=(a@b.transpose(-1,-2))*mult
    exact[:,:,ix]=(qh@kh[:,ix].transpose(-1,-2))/8
    tail=su[h::2,::8];val=sv[h::2]
    truth=att(exact,vh,tail,val)
    yield g,u,mult,exact,ix,vh,tail,val,truth,d[h::2,::8],peak
   x=finish(x,d.view(len(ids),14,16,64),j);w.clear()
def signed(u,fs,top=15):
 x=(u.double()*(top/fs)+.5).floor().clamp_max(top).float()
 a=x[:,0]-x[:,1]-x[:,2]+x[:,3]
 hit=(x==top).float()
 b=hit[:,0]-hit[:,1]-hit[:,2]+hit[:,3]
 return a,b
def evaluate(tup,candidates):
 g,u,mult,exact,ix,v,tail,sv,truth,d,peak=tup
 n=len(u);out=[]
 for full in sorted(set(k[0]for k in candidates)):
  a,b=signed(u,full);choices=[k for k in candidates if k[0]==full]
  for i in range(0,len(choices),8):
   cfg=choices[i:i+8];m=len(cfg)
   boost=t.tensor([c[2]for c in cfg])[None,:,None,None]
   gain=t.tensor([c[1]*full/15 for c in cfg])[None,:,None,None]
   scores=(a[:,None]+b[:,None]*boost)*(mult[:,None]*gain)
   scores[:,:,:,ix]=exact[:,None,:,ix]
   y=att(scores.view(n,m*14,P),v,tail[:,None].expand(-1,m,-1,-1).reshape(n,m*14,16),sv).view(n,m,14,64)
   vals=t.stack([((y-r[:,None])**2).mean((2,3))for r in (truth,d)],2).double().numpy()
   for k,(f,gain_,boost_) in enumerate(cfg):out.append(((f,gain_,boost_),vals[:,k,:]))
 return out
def fit():
 c=sorted(set([(f,g,0)for f in FG for g in GG]+[(f,g,b)for f in F for g in G for b in range(5)]))
 assert len(c)==432
 rr=[];start=time.time();names=list(calibrate());assert len(names)==8
 for tup in cache(names,frozen()):
  group=tup[0];file=CACHE/f'fit{group}.json'
  if not file.exists():
   r=[]
   for (f,g,b),scores in evaluate(tup,c):
    a,d=scores.mean(0)
    r.append(dict(group=group,fs=f,gain=g,b=b,uniform=int(b==0),endpoint=int(f in F and g in G),digital=a,dense=d,peak=tup[-1]))
   file.write_text(json.dumps(r))
  rr.extend(json.loads(file.read_text()))
  print(group,round(time.time()-start,1),len(rr),flush=True)
 write('search',rr);choose()
def choose():
 grid=read('search');pol=[];fixed=frozen()
 for g in groups:
  sub=[r for r in grid if int(r['group'])==g]
  for label,target,arm in [('uniform','digital','uniform'),('endpoint','digital','endpoint'),('uniform','dense','udense'),('endpoint','dense','edense')]:
   valid=[r for r in sub if r[label]=='1'];assert len(valid)==240
   best=min(valid,key=lambda r:float(r[target]))
   pol.append(dict(group=g,mask=fixed[g]['mask'],arm=arm,fs=best['fs'],gain=best['gain'],b=best['b'],loss=best[target]))
 write('policy',pol)
if __name__=='__main__':fit()
