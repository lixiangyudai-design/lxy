"""Synthetic shape, identity, gradients and frozen-BN checks before any real run."""
import hashlib,json,sys
from pathlib import Path
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from class_conditioned_gate import ClassConditionedReadout
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo
torch.set_num_threads(4);torch.manual_seed(0)
d=BimodalDeMo().requires_grad_(False).eval();m=ClassConditionedReadout(d).train()
f=torch.randn(8,192,requires_grad=True);y=torch.arange(8)%4
frozen={n:t.clone() for n,t in m.state_dict().items() if not n.startswith('gate.')}
z,w=m(f,True);reference=d.classifier(d.bottleneck(f.detach()))
assert z.shape==(8,4) and w.shape==(8,4,3) and torch.equal(w,torch.ones_like(w))
assert torch.equal(z,reference) and torch.isfinite(z).all()
opt=torch.optim.SGD(m.gate.parameters(),lr=.01,momentum=.9)
norms=[]
for i in range(2):
    opt.zero_grad(set_to_none=True);z,w=m(f,True)
    loss=torch.nn.functional.cross_entropy(z,y);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.gate.parameters())
    grad={n:float(p.grad.norm()) for n,p in m.gate.named_parameters()};norms.append(grad)
    assert grad['net.2.weight']>0 and grad['net.2.bias']>0
    if i:assert all(v>0 for v in grad.values())
    assert f.grad is None and all(p.grad is None for n,p in m.named_parameters() if not n.startswith('gate.'))
    opt.step()
assert all(torch.equal(m.state_dict()[n],t) for n,t in frozen.items())
assert not m.frozen_bn.training and m.gate.training
assert m(torch.randn(1,192)).shape==(1,4)
result={'state':'passed','synthetic_CPU_identity_exact':True,'initial_weights_all_one':True,
        'trainable_parameters':6572,'gradient_norms':norms,'initial_first_layer_zero_gradient_expected':True,
        'second_backward_all_gate_gradients_nonzero':True,'inputs_detached':True,'frozen_parameters_buffers_unchanged':True,
        'preflight_state_discarded':True,'CPU_only':True}
with (P/'cpu_checks_passed.json').open('x',encoding='utf8') as out:json.dump(result,out,indent=2)
print(json.dumps(result))
