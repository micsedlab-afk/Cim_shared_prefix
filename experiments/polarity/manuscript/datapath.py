"""Vector schematic of offline and online operations in the four-path receiver."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'pdf.fonttype':42,'mathtext.fontset':'stix'})
fig,ax=plt.subplots(figsize=(7.1,3.04))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,510),ylim=(0,218));ax.axis('off')
ink='#132438';blue='#145889';green='#176653'
def txt(x,y,s,c=ink,sz=8.5,**kwargs):
    ax.text(x,y,s,ha='center',va='center',color=c,fontsize=sz,**kwargs)
def box(x,y,w,h,s,col=ink):
    fill={blue:'#e5f1fc',green:'#eaf5ee',ink:'#f7f8fa'}[col]
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=col,lw=.8))
    txt(x+w/2,y+h/2,s,col)
def link(*p,c=ink):
    if len(p)>2:ax.plot(*zip(*p[:-1]),color=c,lw=.85)
    ax.add_patch(FancyArrowPatch(p[-2],p[-1],arrowstyle='-|>',mutation_scale=8,lw=.85,color=c,shrinkA=0,shrinkB=0))
txt(48,208,'Offline calibration',sz=9,fontweight='bold')
box(3,164,92,32,'Calibration queries,\nkeys and values')
box(112,164,100,32,'Generate candidate\nsign masks')
box(229,164,121,32,'Evaluate attention error\non the range and gain grid')
box(367,164,139,32,'Group configuration\n64-bit mask, range and gain')
for x,y in [(95,112),(212,229),(350,367)]:link((x,180),(y,180))
ax.plot([2,507],[149,149],color='#90979c',lw=.6,ls='--')
txt(57,139,'Online score calculation',sz=9,fontweight='bold')
txt(309,139,'Configuration is fixed for all queries in a layer and KV head.',sz=8)
box(3,94,83,29,'Key at write\n4-bit channels')
box(3,51,83,29,'Query at read\n4-bit channels')
box(104,51,72,72,'Sign XOR\nand register\n\n64 channels',blue)
link((86,108),(104,108));link((86,65),(104,65))
box(195,51,101,72,'SRAM partial sums\n\n$++$      $+-$\n$-+$      $--$\nThree key bit planes',green)
link((176,108),(195,108));link((176,65),(195,65))
box(314,51,68,72,'Four 4-bit\nADC codes\n\nRange $F$',green)
for y in [65,80,95,110]:link((296,y),(314,y))
box(400,51,106,72,'Signed reconstruction\nand scaling\n\n16-bit score',blue)
link((382,87),(400,87))
box(316,3,118,30,'Softmax weights and\nshared exponent')
box(148,3,144,30,'Six-lane weighted value sum',blue)
link((452,51),(452,18),(434,18));link((316,18),(292,18))
txt(67,18,'Value vectors',sz=8.5);link((98,18),(148,18))
fig.savefig('datapath.pdf',bbox_inches='tight',pad_inches=.01)
