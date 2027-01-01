"""Common state generator and static per-group selection."""
from fit_joint import *
def evaluation(tag):
 root0=dm.root;win0=dm.windows
 try:
  dm.root=lambda t,train:CACHE
  dm.windows=lambda t,train:list(passages(t))
  yield from dm.teacher(tag,False)
 finally:dm.root=root0;dm.windows=win0
def policies(tag):
 pol=controls(tag);post={}
 for row in table(tag+'_policy'):
  g=int(row['group']);u=row['arm'];pol[g,u]=float(row['fs']),float(row['gain'])
  post[g,u]=t.tensor([-1. if x=='1'else 1. for x in row['word']])
 assert len(post)==len(basis(tag))*len(arms)
 return pol,post
