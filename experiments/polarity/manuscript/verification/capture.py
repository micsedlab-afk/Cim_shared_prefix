"""Write input vectors and an independent score oracle. Run from experiments/polarity."""
import sys, struct, hashlib, json
from inputs_policy import *
from pathlib import Path
assert sys.byteorder=='little'
tag=sys.argv[1]
assert tag in ('q','s')
here=Path(__file__).parent
rows={(x['window'],int(x['group']),x['arm']):x for x in table(tag+'_local')}
for x in table(tag+'_inputs'):
    seq,k,v=t.load(CACHE/(x['window']+'.pt'),weights_only=True)
    for field,tensor in [('token',seq),('K',k),('V',v)]:
        assert sm.sha(tensor)==x[field]
assert (here/(tag+'_inputs.csv')).read_bytes()==(OUT/(tag+'_inputs.csv')).read_bytes()
pol,post=policies(tag)
# Capture original scales alongside the unchanged teacher, with no second quantization.
scales=[]
original=dm.quant
def observer(x):
    a,s=original(x)
    scales.append(s)
    return a,s
dm.quant=observer
with open('build/'+tag+'_boundary.bin','wb') as stream:
    fn=np.interp(np.arange(241),np.arange(0,241,16),
                 np.array(json.loads(Path('response.json').read_text())['plane_mV'])/(670/192))
    fn.astype('<f8').tofile(stream)
    for names,g,a,b,ix,mult,*rest in evaluation(tag):
        sq,sk=scales
        scales.clear()
        assert t.equal(mult,sq[:,:,None]*sk[:,None,:]/8)
        keep=np.ones(P,bool);keep[ix]=False
        n,m,_=a.shape; xp.M=m
        for arm_id,arm in enumerate(['base','fixed']):
            f,gain=pol[g,arm];s=post[g,arm]
            assert pol[g,arm]==pol[g,'base']
            mask=sum(1<<j for j,z in enumerate(s.tolist()) if z<0)
            assert arm_id or mask==0
            raw,_=xp.planes(a*s,b*s)
            r=(raw.double()*(15./f)+.5).floor()
            z=xp.code(raw,t.full((n,),f,dtype=t.double)).long()[:,:,keep]
            iq=(sq.double()*(f*gain)*(4096./120)).round().long()
            ik=(sk.double()*4096).round().long()
            assert min(iq.min(),ik.min())>=0 and max(iq.max(),ik.max())<=65535
            shift=t.bucketize(iq*ik.amax(1,True)*30,65535*(16384<<t.arange(8,dtype=t.long)),right=True)
            assert shift.max()<=7
            prod=z*iq[:,:,None]*ik[:,None,keep]
            reference=(((prod>>shift[:,:,None])+16384)>>15).clamp(-32768,32767)
            for i,name in enumerate(names):
                key=name,g,arm; record=rows[key]
                hist=r[i].amax(0)[:,keep]
                clips=int((hist>15).sum());at15=int((hist>=15).sum())
                assert clips==int(record['clips']) and m*int(keep.sum())==int(record['rows'])
                stream.write(struct.pack('<IIIQdII',arm_id,m,int(keep.sum()),mask,15./f,clips,at15))
                for data,dtype in [(a[i],'i1'),(b[i,keep],'i1'),(iq[i],'<u2'),(ik[i,keep],'<u2'),
                                   (shift[i],'u1'),(reference[i],'<i2')]:
                    data.numpy().astype(dtype).tofile(stream)
        print(tag,g,flush=True)
dm.quant=original
