"""Synthetic CPU checks, not medical-data training, inference, or evaluation."""
from pathlib import Path
import hashlib,json,urllib.request
import torch
from torch import nn
from cross_mask_residual_draft import CrossMaskResidual

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
torch.set_num_threads(2)
torch.manual_seed(20261021)
result={'scope':'Synthetic random CPU inputs only. No EI checkpoint loaded, no GPU, no clinical inference, no train/val/Test data.',
        'torch':torch.__version__,'checks':{},'sources':[]}
saved=torch.get_rng_state().clone()
m=CrossMaskResidual().double()
result['checks']['initialization_preserves_cpu_rng']=torch.equal(saved,torch.get_rng_state())
assert result['checks']['initialization_preserves_cpu_rng']
result['parameters']=sum(p.numel() for p in m.parameters())
assert result['parameters']==197120
o=torch.randn(8,768,dtype=torch.float64,requires_grad=True)
f=torch.randn(8,768,dtype=torch.float64,requires_grad=True)
base=torch.randn(8,4,dtype=torch.float64)
labels=torch.tensor([0,1,2,3,0,1,2,3])
delta=m(o,f)
assert torch.equal(delta,torch.zeros_like(delta))
assert torch.equal(base+delta,base)
result['checks']['initial_baseline_logits_exact']=True
opt=torch.optim.SGD(m.parameters(),lr=.01)
grads=[]
for step in range(2):
    opt.zero_grad(set_to_none=True)
    loss=nn.functional.cross_entropy(base+m(o,f),labels)
    loss.backward()
    g={n:float(p.grad.norm()) if p.grad is not None else None for n,p in m.named_parameters()}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert o.grad is None and f.grad is None
    assert g['head.weight']>0
    if step==0:
        assert all(v==0 for k,v in g.items() if k!='head.weight')
    else:
        assert all(v>0 for v in g.values())
    opt.step();grads.append(g)
result['checks']['gradient_norms_first_two_synthetic_updates']=grads
result['checks']['upstream_features_detached']=True
with torch.no_grad():
    # Check AFTER a nonzero classifier update; checking only the zero output
    # would conceal unintended batch interactions.
    all_output=m(o,f)
    single=m(o[2:3],f[2:3])
    max_difference=float((single-all_output[2:3]).abs().max())
    assert max_difference<1e-12
    perm=torch.tensor([4,1,7,3,6,0,2,5])
    assert torch.allclose(m(o[perm],f[perm]),all_output[perm],atol=1e-12,rtol=0)
    result['checks']['case_output_independent_of_other_batch_cases_max_error']=max_difference
    result['checks']['batch_permutation_equivariant']=True
    assert not torch.equal(m(o,f),m(o.flip(0),f))
    assert not torch.equal(m(o,f),m(o,f.flip(0)))
    result['checks']['both_modalities_affect_nonzero_head']=True
    for b in [1,8]:
        assert torch.isfinite(m(torch.zeros(b,768,dtype=torch.float64),torch.zeros(b,768,dtype=torch.float64))).all()
    mf=CrossMaskResidual().float()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        z=mf(torch.randn(8,768),torch.randn(8,768))
        assert z.shape==(8,4) and torch.isfinite(z).all()
    result['checks']['cpu_bf16_forward_finite']=True

# Read author files as bytes only; never import or execute their top-level code.
old=HERE.parent/'proposal_three_modules_20261020'
manifest=json.loads((old/'source_manifest.json').read_text('utf-8'))
for src in manifest[:2]:
    path=old/'author_sources'/src['file']
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==src['sha256']
    entry={'file':str(path),'url':src['url'],'saved_sha256':digest}
    try:
        with urllib.request.urlopen(src['url'],timeout=25) as r:raw=r.read()
        entry['current_author_sha256']=hashlib.sha256(raw).hexdigest()
        entry['saved_snapshot_matches_live']=entry['current_author_sha256']==digest
    except Exception as error:
        entry['live_check_error']=type(error).__name__+': '+str(error)
    result['sources'].append(entry)
result['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'cross_mask_residual_draft.py',Path(__file__)]}
result['status']='synthetic_cpu_checks_passed'
(HERE/'cpu_probe_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':result['status'],'parameters':result['parameters'],
 'author_snapshot_live_matches':[s.get('saved_snapshot_matches_live') for s in result['sources']],
 'batch_dependence_max_error':max_difference},ensure_ascii=True))
