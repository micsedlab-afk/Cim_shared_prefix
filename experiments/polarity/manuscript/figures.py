"""Rebuild all three vector figures from raw records. Run in manuscript/ within the supplement."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv,os
root=Path(os.environ.get('RESULTS','../joint/results'))
def read(k):return list(csv.DictReader(open(root/(k+'.csv'))))
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':8.6,'axes.labelsize':9,'axes.linewidth':.6,'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.size':2.8,'ytick.major.size':2.8})
blue='#13538D';brick='#AB4226';green='#167765'
fig,axs=plt.subplots(1,2,figsize=(7.1,2.38))
fig.subplots_adjust(left=.081,right=.989,bottom=.22,top=.855,wspace=.265)
for ax,t in zip(axs,'qs'):
 a=read(t+'_policy');b=read('summary')
 ks=['base','fixed','retuned','pair','joint','random']
 means=[np.mean([float(r['loss'])for r in a if r['arm']==k])for k in ks]
 test=[float(next(r['mse']for r in b if r['arm']==k and r['model']==t))for k in ks]
 for i,(vals,cl) in enumerate([(means,blue),(test,brick)]):
  ax.bar(np.arange(5)+(-.18 if not i else .18),100*(np.array(vals[1:])/vals[0]-1),.35,color=cl,hatch=None if not i else '//',edgecolor='white',linewidth=.25,label=['Calibration','Held out'][i],zorder=3)
 ax.axhline(0,color='black',lw=.6,zorder=4);ax.grid(axis='y',color='0.87',lw=.5)
 ax.set_xticks(np.arange(5),['Balanced','Refit','Pair','Joint','Random']);ax.tick_params(pad=3,labelsize=7.6)
 ax.set_ylim(-21,42);ax.set_yticks([-20,-10,0,10,20,30,40]);ax.set_title('(a) Qwen2.5-0.5B' if t=='q'else'(b) SmolLM2-135M',fontsize=9,pad=5)
 if t=='q':ax.set_ylabel('Output MSE change (%)');ax.legend(frameon=False,loc='upper right',ncol=2,handlelength=1.2)
fig.savefig('transfer.pdf',bbox_inches='tight',pad_inches=.025)
fig,axs=plt.subplots(1,2,figsize=(7.05,2.37))
fig.subplots_adjust(left=.09,right=.986,bottom=.225,top=.85,wspace=.28)
for ax,t in zip(axs,'qs'):
 data=read(t+'_bounds')
 z={}
 for u in ['base','joint']:
  tmp=[r for r in data if r['arm']==u]
  z[u]=[sum(int(r[k])for r in tmp)*100/sum(int(r['rows'])for r in tmp)for k in ['low','diglow','mid','dighigh','high']]
 for j,u in enumerate(['base','joint']):
  x=np.array([0,1])+(j-.5)*.24
  y=z[u][2]
  ax.errorbar(x,[y,y],yerr=[[y-z[u][1],y-z[u][0]],[z[u][3]-y,z[u][4]-y]],fmt=['o','s'][j],color=[blue,brick][j],capsize=4,ms=4.5,elinewidth=1.3,label='Identity' if u=='base' else 'Joint')
 ax.grid(axis='y',color='0.87',lw=.5);ax.set_xticks([0,1],['Curve only','Curve + path offsets']);ax.set_xlim(-.48,1.48)
 ax.set_ylim(0,12);ax.set_yticks(np.arange(0,13,2))
 if t=='q':ax.set_ylabel('Forced scores (%)');ax.legend(frameon=False,ncol=2,loc='upper left',handlelength=1)
 ax.set_title('(a) Qwen2.5-0.5B' if t=='q'else'(b) SmolLM2-135M',fontsize=9,pad=5)
fig.savefig('limits.pdf',bbox_inches='tight',pad_inches=.025)
plt.close('all')
rows=read('exposure')
fig,axes=plt.subplots(1,2,figsize=(7.08,2.89),sharex=True,sharey=True)
fig.subplots_adjust(left=.085,right=.988,bottom=.254,top=.886,wspace=.115)
for ax,t,label in zip(axes,'qs',['(a) Qwen2.5-0.5B','(b) SmolLM2-135M']):
 x=np.array([1.13,1.40])
 ax.set_xlim(x);ax.set_ylim(.95,1.92)
 ax.set_xticks(np.arange(1.15,1.401,.05))
 ax.set_yticks(np.arange(1,1.91,.2))
 ax.grid(axis='y',linewidth=.45,color='0.85')
 ax.fill_between(x,.95,x,color='#edf4f8',zorder=-2)
 ax.plot(x,x,color='#2e3946',lw=1,ls='--',zorder=1)
 for panel,symbol,color,legend in [('initial','o',blue,'First set'),('followup','^','#137354','Second set'),('current','s',brick,'Current set')]:
  a=[z for z in rows if z['model']==t and z['panel']==panel]
  assert len(a)==8
  X=[float(z['break_even']) for z in a];Y=[float(z['probability_ratio']) for z in a]
  assert all(1.13<u<1.40 and .95<v<1.92 for u,v in zip(X,Y))
  ax.scatter(X,Y,s=21,marker=symbol,edgecolors=color,linewidth=.9,facecolors='none' if panel!='current' else color,label=legend,zorder=4)
 ax.set_title(label,fontsize=9.4,pad=5)
 ax.tick_params(pad=3,labelsize=8.5)
axes[0].set_ylabel('Mean probability per clip, Balanced / Identity',fontsize=8.2)
axes[0].text(1.145,1.75,'Higher clipped mass',fontsize=8.3,color='#263846')
axes[1].text(1.388,1.02,'Lower clipped mass',ha='right',fontsize=8.3,color='#263846')
fig.text(.53,.108,'Clip count, Identity / Balanced',ha='center',fontsize=9)
from matplotlib.lines import Line2D
h,labels=axes[0].get_legend_handles_labels()
h.append(Line2D([0],[0],ls='--',color='#2e3946',lw=1))
fig.legend(h,labels+['Unchanged clipped mass'],loc='lower center',bbox_to_anchor=(.53,-.01),ncol=4,frameon=False,handlelength=1.4,columnspacing=1.6,handletextpad=.45)
fig.savefig('exposure.pdf',bbox_inches='tight',pad_inches=.03)
