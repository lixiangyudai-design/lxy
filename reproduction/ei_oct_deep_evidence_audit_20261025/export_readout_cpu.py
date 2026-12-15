"""Read only six existing tensors from the pinned EI checkpoint on CPU.
No network/model construction, forward, backward, optimizer, or GPU use.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
T=Path(__file__).resolve().parent;R=T.parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
torch.set_num_threads(2);torch.set_grad_enabled(False)
ref=json.loads((R/'reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json').read_text())
expected='7f5acc62ba2a152b600c1a0c3513d041ba98f77b0b4fe9aeb515c9586ab38dc5'
assert ref['checkpoint_sha256']==expected and sha(ref['checkpoint'])==expected
state=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
names={'cfp_W':'second_backbones.0.fc.weight','cfp_b':'second_backbones.0.fc.bias','oct_W':'second_backbones.1.fc.weight','oct_b':'second_backbones.1.fc.bias','route_W':'route.weight','route_b':'route.bias'}
out={};details={}
for name,key in names.items():
 x=state[key].detach().cpu().contiguous();assert torch.isfinite(x).all() and x.dtype==torch.float32
 out[name]=x.numpy().copy();details[key]=dict(shape=list(x.shape),dtype=str(x.dtype),SHA256=hashlib.sha256(out[name].tobytes()).hexdigest())
assert out['oct_W'].shape==out['cfp_W'].shape==(4,768) and out['route_W'].shape==(2,1536)
assert out['oct_b'].shape==out['cfp_b'].shape==(4,) and out['route_b'].shape==(2,)
assert not (T/'readout_state.npz').exists()
np.savez_compressed(T/'readout_state.npz',**out)
assert sha(ref['checkpoint'])==expected and not torch.cuda.is_initialized()
receipt=dict(state='exported_existing_tensors',time_unix=time.time(),checkpoint=ref['checkpoint'],checkpoint_SHA256_before=expected,checkpoint_SHA256_after=expected,readout_SHA256=sha(T/'readout_state.npz'),tensors=details,torch_version=torch.__version__,GPU_used=False,model_forward_calls=0,backward=0,training_updates=0,no_Test=True)
with (T/'head_export_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps(receipt),flush=True)
