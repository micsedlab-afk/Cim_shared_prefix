import sys
import decoder_joint,local_joint,robust
for job in (local_joint.local,decoder_joint.run,robust.stress):
 print('begin',job.__name__,flush=True)
 job(sys.argv[1])
 print('end',job.__name__,flush=True)
