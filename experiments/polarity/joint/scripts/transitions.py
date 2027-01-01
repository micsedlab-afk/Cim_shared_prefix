"""Exploratory paired event audit using NumPy integer products, independent of production ADC."""
from validate_signals import numpy_codes,curve
from inputs_policy import *
def run(tag):
 pol,post=policies(tag);out=[];fn=curve(0)
 for names,g,a,b,ix,mult,exact,tail,v,sv,truth,d in evaluation(tag):
  keep=np.ones(P,bool);keep[ix]=False
  pr=t.cat((exact,tail),-1).softmax(-1)[:,:,:P].double().numpy()
  f=pol[g,'base'][0]
  assert pol[g,'fixed']==pol[g,'base']
  cuts=[]
  for arm in ['base','fixed']:
   u=numpy_codes(a.numpy(),b.numpy(),post[g,arm].numpy(),fn)
   cuts.append((np.floor(.5+u.astype('d')*(15./f))>15).any(axis=1)&keep)
  x,y=cuts
  z={'removed':x&~y,'added':y&~x,'common':x&y,'clear':~x&~y&keep}
  for i,name in enumerate(names):
   out.append(dict(window=name,group=g,**{k:int(b[i].sum()) for k,b in z.items()},
     **{k+'_mass':float((pr[i]*b[i]).sum()/a.shape[1]) for k,b in z.items()}))
 save(tag+'_transitions',out)
 print(tag,'paired ADC audit',[(k,sum(r[k]for r in out))for k in z],flush=True)
if __name__=='__main__':run(sys.argv[1])
