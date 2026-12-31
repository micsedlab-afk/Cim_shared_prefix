from pathlib import Path
import subprocess,concurrent.futures,hashlib,gzip,os
root="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/d423e8686248803f39528875fbe37526f4da0349/"
p=Path('pdk');p.mkdir(exist_ok=True)
tasks=[]
for x in ['lef/asap7_tech_1x_201209.lef','lef/asap7sc7p5t_28_R_1x_220121a.lef','rcx_patterns.rules','setRC.tcl','openRoad/tapcell.tcl','openRoad/pdn/global_connect.tcl','openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl','openRoad/make_tracks.tcl','fastroute.tcl']:
 tasks.append(('flow/platforms/asap7/'+x,Path(x).name))
for corner in ['SS','FF','TT']:
 for line in Path('asap7.lock').read_text().splitlines():
  f=line.split()[1].replace('_TT_','_'+corner+'_')
  f=f.replace('SIMPLE_RVT_FF_nldm_211120','SIMPLE_RVT_FF_nldm_250407')
  tasks.append((f,('' if corner=='TT' else corner+'_')+Path(f).name.split('_')[1]+'.lib'))
def get(z):
 f,name=z; dest=p/name
 if not dest.exists():
  if os.getenv('ORFS_ROOT'):data=(Path(os.environ['ORFS_ROOT'])/f).read_bytes()
  else:data=subprocess.check_output(['curl','-fsSL','--max-time','90','--retry','2',root+f])
  dest.write_bytes(gzip.decompress(data) if f.endswith('.gz') else data)
 return hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+str(dest)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 hashes='\n'.join(pool.map(get,tasks))+'\n'
lock=Path('platform.sha256')
assert hashes==lock.read_text()
print('PASS',len(tasks),'platform files')
