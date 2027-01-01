"""Evaluate successive WikiText-2 windows. Run from Final/task1."""
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from safetensors import safe_open
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

ap = argparse.ArgumentParser()
ap.add_argument('model',type=Path)
ap.add_argument('parquet',type=Path)
ap.add_argument('--windows',type=int,default=4)
ap.add_argument('--length',type=int,default=256)
args=ap.parse_args()
torch.set_num_threads(4)
torch.set_grad_enabled(False)
cfg=Qwen3_5TextConfig(**json.loads((args.model/'config.json').read_text())['text_config'])
cfg._attn_implementation='eager'
with torch.device('meta'):
    net=Qwen3_5ForCausalLM(cfg)
shard=next(args.model.glob('*.safetensors'))
with safe_open(str(shard),framework='pt') as sf:
    params={k.replace('model.language_model.','model.'):sf.get_tensor(k).float()
            for k in sf.keys() if k.startswith('model.language_model.')}
    params['lm_head.weight']=params['model.embed_tokens.weight']
    net.load_state_dict(params,assign=True,strict=True)
del params
# Rebuild nonpersistent buffers (rotary embeddings) on CPU.
for mod in net.modules():
    if hasattr(mod,'inv_freq') and mod.inv_freq.is_meta:
        fresh=type(mod)(config=cfg,device='cpu')
        mod.inv_freq=fresh.inv_freq
        if hasattr(fresh,'original_inv_freq'): mod.original_inv_freq=fresh.original_inv_freq
net.eval()
assert not any(x.is_meta for x in net.buffers())
tok=Tokenizer.from_file(str(args.model/'tokenizer.json'))
text='\n\n'.join(pq.read_table(args.parquet)['text'].to_pylist())
ids=tok.encode(text,add_special_tokens=False).ids
n=args.windows*args.length
assert len(ids)>=n
windows=torch.tensor(ids[:n]).reshape(args.windows,args.length)
def quant(x):
    s=x.abs().amax(-1,keepdim=True)/127
    s=torch.where(s==0,1.,s)
    return (x/s).round().clamp(-127,127).to(torch.int8),s

def fake_activation(module,inputs):
    q,s=quant(inputs[0])
    if module is net.model.layers[0].mlp.gate_proj and not captured:
        captured.append(True)
        w,sw=quant(module.weight[:32])
        np.savez('gate.npz',x=q[0,0].numpy(),w=w.numpy(),sx=s[0,0].numpy(),sw=sw.numpy())
    return (q.float()*s,)

def measure():
    nll=[]
    for seq in windows:
        logits=net(input_ids=seq[None],use_cache=False).logits[0,:-1]
        nll.append(nn.functional.cross_entropy(logits,seq[1:]).item())
        print(nll,flush=True)
        del logits
    return dict(nll=nll,ppl=math.exp(sum(nll)/len(nll)))
result=dict(length=args.length,windows=args.windows,scored=n-args.windows,
            tokens_sha256=hashlib.sha256(windows.numpy().tobytes()).hexdigest())
result['fp32']=measure()
captured=[]
layers=weights=rows=0
for name,m in net.model.named_modules():
    if isinstance(m,nn.Linear):
        q,s=quant(m.weight)
        m.weight.copy_(q.float()*s)
        m.register_forward_pre_hook(fake_activation)
        weights+=q.numel()
        rows+=s.numel()
        layers+=1
result.update(layers=layers,weights=weights,rows=rows)
result['w8a8']=measure()
print(result)
Path('metrics.json').write_text(json.dumps(result,indent=2))
