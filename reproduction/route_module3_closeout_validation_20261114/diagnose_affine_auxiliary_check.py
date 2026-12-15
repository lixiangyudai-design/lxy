"""Recover metadata of an already completed fit; no parameter updates or internal evaluation."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from run_closeout import Head,data,calibration
P=Path(__file__).resolve().parent;O=P/'run'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((P/'protocol.json').read_text(encoding='utf-8'));sp=json.loads(Path(c['sources']['split']).read_text(encoding='utf-8'))
torch.set_num_threads(4);source=O/'AFFINE_CONTROL_SEED0/failed_state_DIAGNOSTIC_ONLY.pt';ck=torch.load(source,map_location='cpu',weights_only=True)
with (O/'steps.jsonl').open(encoding='utf-8') as q:logs=[json.loads(x) for x in q]
assert logs[-1]['stop']=='NO_COMMON_DESCENT' and ck['accepted_updates']==100 and ck['attempts']==101
ids,y,cache=data(c['sources']['cache'],np.asarray(sp['fit_indices']));f,o,g,base=cache
m=Head('Identity',0).eval();zero=Head('Identity',0).eval();m.load_state_dict(ck['state_dict'])
assert all(torch.equal(x,zero.hidden.state_dict()[n]) for n,x in m.hidden.state_dict().items())
assert all(torch.isfinite(v).all() for v in m.state_dict().values())
with torch.inference_mode():
    out=m(f,o,g);x=out['condition_features'];delta=out['delta']
    fold32=F.linear(x,m.output.weight@m.hidden.weight,m.output.weight@m.hidden.bias+m.output.bias)
    xd=x.double();w1=m.hidden.weight.double();b1=m.hidden.bias.double();w2=m.output.weight.double();b2=m.output.bias.double()
    two64=F.linear(F.linear(xd,w1,b1),w2,b2);one64=F.linear(xd,w2@w1,w2@b1+b2)
    error32=float((fold32-delta).abs().max());error64=float((two64-one64).abs().max())
    assert torch.isfinite(delta).all() and torch.isfinite(out['prediction']).all() and (out['route']>=0).all()
    k,upper,closed=calibration(f.numpy(),o.numpy(),g.numpy(),y,base.numpy(),delta.numpy())
assert error32>1e-5 and error64<1e-10
r=dict(state='COMPLETED_FIT_AUXILIARY_FP32_FOLD_CHECK_FAILED',source_checkpoint=str(source),source_checkpoint_SHA256=sha(source),accepted_updates=100,attempts=101,normal_training_stop='NO_COMMON_DESCENT',FP32_raw_fold_max_delta_error=error32,original_fold_bound=1e-5,fold_bound_passed=False,FP64_algebra_fold_max_error=error64,raw_delta_max_abs=float(delta.abs().max()),checkpoint_finite=True,hidden_unchanged=True,actual_unfolded_readout_finite_and_nonnegative=True,fit_calibration_kappa=k,fit_safe_upper=upper,fit_safe_upper_closed=closed,folded_implementation_not_deployed=True,metadata_completion_may_reuse_exact_saved_state=True,training_retry=False,extra_training_updates=0,internal_evaluated=False)
with (P/'affine_auxiliary_failure_review.json').open('x',encoding='utf-8') as q:json.dump(r,q,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=False,indent=2))
