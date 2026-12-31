from design import *
P=2048
def low(n):
 r=min([i for i in rows('frontier') if int(i['budget'])==n],key=lambda x:float(x['residual_proxy']))
 return set(map(int,r['mask'].split()))
fullgroups={'dense':set(range(48)),'h0':set(),**{'h'+str(n):low(n) for n in (4,5,6,7)},'h7mid':low(7),'h8':front[2]}
def slots(a,g):
 D=fullgroups[a]
 if g in D:return None
 n,rest=divmod((8-len(D))*P,48-len(D))
 n+=sum(i not in D for i in range(g))<rest
 if n==0:return []
 if a=='h7mid':return list(range((P-n)//2,(P-n)//2+n))
 return list(range(4))+list(range(P-n+4,P))
for tag in list(fullgroups)[1:]:
 assert sum(P if g in fullgroups[tag] else len(slots(tag,g)) for g in range(48))==16384
