"""Check the newly written token wrapper only; not a replacement for real EI checks."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import torch,json,hashlib
from gate import OCTFrequencyGate
H=Path(__file__).resolve().parent;torch.manual_seed(0);torch.set_num_threads(1)
x=torch.randn(2,1024,768);results=[];initial=None
def digest(model):
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):h.update(n.encode());h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()
for method in ['top1','top16']:
    m=OCTFrequencyGate(method).eval();before=digest(m)
    if initial is None:initial={n:p.detach().clone() for n,p in m.named_parameters()}
    else:assert all(torch.equal(p,initial[n]) for n,p in m.named_parameters())
    out=m(x);assert torch.equal(out,x) and out.shape==x.shape
    params=list(m.named_parameters());grads=torch.autograd.grad(out.square().mean(),[p for n,p in params])
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert float(grads[0].norm())==0 and float(grads[1].norm())>0
    assert digest(m)==before
    results.append(dict(method=method,metadata=m.last_metadata,parameters=sum(p.numel() for p in m.parameters()),
        gradients={n:float(g.norm()) for (n,p),g in zip(params,grads)},parameters_and_buffers_unchanged=True))
with (H/'local_wrapper_check.json').open('x',encoding='utf-8') as f:json.dump(dict(status='SYNTHETIC_WRAPPER_PASS_ONLY',results=results,EI='NOT_RUN',BF16='NOT_RUN',updates=0),f,indent=2)
print(json.dumps(results,ensure_ascii=True))
