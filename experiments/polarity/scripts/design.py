from pathlib import Path
import csv
def rows(s):return list(csv.DictReader(open('frozen/'+s+'.csv')))
pol=rows('policy')
fs0=[float(r['head_fs']) for r in pol]
assert len(pol)==48
unsafe={2*int(r['layer'])+int(r['head']) for r in rows('calibration') if float(r['kmax'])*4096>65535}
assert unsafe=={0,1,3,16}
front={int(i['split']):set(map(int,i['mask'].split())) for i in rows('frontier') if i['budget']=='8'}
core=front[2]&front[4]
assert core|{6}==front[2] and core|{19}==front[4]
earliest=unsafe|set(sorted(set(range(48))-unsafe)[:4])
assert earliest=={0,1,2,3,4,5,6,16}
masks={'dense':set(range(48)),'all':set(),'first':set(range(8)), 'earliest':earliest,
       **{'s'+str(s):front[s] for s in [0,2,4,6]},'neither':core,'both':core|{6,19},
       'firstB':set(range(8)),'firstR':set(range(8)),'s2R':front[2],'allR':set()}
names=list(masks)
if __name__=='__main__':
 with open('frozen/masks.csv','w') as f:
  for a,p in masks.items():
   f.write(f"{a},{len(p)},{sum((2*j in p)!=(2*j+1 in p) for j in range(24))},"+' '.join(map(str,sorted(p)))+'\n')
