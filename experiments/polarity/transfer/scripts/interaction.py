"""Descriptive finite contrasts. For each square of the intervention cube, the best
additive approximation in maximum absolute error has residual |I|/4."""
from statistics_report import read,write,np,dev,test,arms,books,old
import itertools
def run():
 rr=[];counts=[];ll=[]
 for panel,names,titles in [('dev',dev,['1661','1228']),('test',test,books)]:
  src=read(panel+'_targets')
  for metric in ['kl','kld','nll']:
   values={(r['window'],int(r['arm'][1]),int(r['position'])):float(r[metric]) for r in src if r['arm'].startswith('m')}
   mat=np.array([[[values[w,a,t] for t in range(16)]for w in names] for a in range(8)])
   assert mat.shape==(8,16,16)
   avg=mat.mean((1,2))
   bybook=mat.reshape(8,len(titles),-1).mean(2)
   d=mat[7]-mat[0]
   ll.append(dict(panel=panel,metric=metric,mean=d.mean(),median_window=np.median(d.mean(1)),window_wins=int((d.mean(1)<0).sum()),median_token=np.median(d),wins=int((d<0).sum()),low_after_omit_one=(d.sum()-d.max())/255,high_after_omit_one=(d.sum()-d.min())/255,low_after_omit_16=np.sort(d.ravel())[:-16].mean(),high_after_omit_16=np.sort(d.ravel())[16:].mean()))
   for a,b in itertools.combinations([1,2,4],2):
    for k in (0,7-a-b):
     index=[k,k+a,k+b,k+a+b];x,y,z,t=avg[index]
     interaction=(t-z)-(y-x)
     # A linear functional with l1 norm 4 gives a lower bound. Construct a matching plane.
     e=interaction*np.array([1,-1,-1,1])/4
     fit=avg[index]-e
     assert abs(fit[3]-fit[1]-fit[2]+fit[0])<1e-13
     u,v,w,r=bybook[index]
     rr.append(dict(panel=panel,metric=metric,first=a,second=b,base=k,first_alone=y-x,first_given_second=t-z,second_alone=z-x,second_given_first=t-y,interaction=interaction,minimax=abs(interaction)/4,first_flips=int(((v-u)*(r-w)<0).sum()),second_flips=int(((w-u)*(r-v)<0).sum())))
 write('squares',rr);write('influence',ll)
 print('PASS 36 additive lower bounds and explicit attaining fits')
if __name__=='__main__':run()
