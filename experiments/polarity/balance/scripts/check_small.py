"""Numerical validation at full precision against Transformers and a separate split-cache path."""
from small import *
from transformers import LlamaForCausalLM,LlamaConfig
import transformers
load()
model=LlamaForCausalLM.from_pretrained(SM,local_files_only=True,torch_dtype=t.float32,attn_implementation='sdpa').eval()
rows=[]
for n,s in list(items(True))[:2]:
 seq=s[:257]
 y,_,_=forward(seq,False);z=readout(y[-16:])
 ref=model(input_ids=seq[None],use_cache=False,logits_to_keep=16).logits[0]
 delta=(z-ref).abs()
 p=ref.double().log_softmax(-1)
 kl=(p.exp()*(p-z.double().log_softmax(-1))).sum(-1)
 print(n,delta.max().item(),kl.mean().item(),flush=True)
 rows.append(dict(window=n,positions=len(z),max_logit=delta.max().item(),mean_logit=delta.mean().item(),mean_kl=kl.mean().item(),same_argmax=int((z.argmax(-1)==ref.argmax(-1)).sum()),version=transformers.__version__))
 assert delta.max()<.002 and kl.mean()<1e-7
write('smol_reference',rows)
