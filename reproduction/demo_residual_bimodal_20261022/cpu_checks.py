"""Synthetic CPU checks only; actual cached-data smoke is a separate gate."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import torch
from torch import nn
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from residual_demo import ResidualDeMo,FrozenEIReadout,LiveFrozenEIResidualDeMo
from reproduction.shared_gate_control_20261019 import tensor_hash

torch.set_num_threads(4);torch.manual_seed(77)
for name in ['screen.py','residual_demo.py','run_phase.py','cpu_checks.py']:
    ast.parse((P/name).read_text(encoding='utf8'))
cfg=json.loads((P/'protocol.json').read_text())
initial=torch.load(ROOT/cfg['initial_demo'],map_location='cpu',weights_only=True)
head=ResidualDeMo(cfg['alpha']);head.demo.load_state_dict(initial['state_dict'],strict=True)
tokens=torch.randn(8,2,1025,768,requires_grad=True)
base=torch.randn(8,4,requires_grad=True)
labels=torch.arange(8)%4
opt=torch.optim.SGD([p for p in head.parameters() if p.requires_grad],lr=.01)
assert {id(p) for p in head.parameters() if p.requires_grad}=={id(p) for g in opt.param_groups for p in g['params']}
before=tensor_hash(head.state_dict().items())
opt.zero_grad(set_to_none=True)
result=head(tokens,base)
assert result['final_logits'].shape==result['delta_logits'].shape==result['ei_logits'].shape==(8,4)
assert torch.equal(result['final_logits'],base.detach()+head.alpha*result['delta_logits'])
loss=nn.functional.cross_entropy(result['final_logits'],labels);loss.backward()
norms={n:float(p.grad.norm()) for n,p in head.named_parameters() if p.requires_grad}
assert len(norms)==39 and all(v>0 for v in norms.values())
assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
assert tokens.grad is None and base.grad is None
correction=float((head.alpha*result['delta_logits']).abs().max().detach())
assert correction<=cfg['initial_max_abs_correction_gate']
opt.step();assert tensor_hash(head.state_dict().items())!=before
head.eval();before=tensor_hash(head.state_dict().items())
with torch.no_grad():
    a=head(tokens[:1],base[:1]);assert a['final_logits'].shape==(1,4)
assert tensor_hash(head.state_dict().items())==before

class MockEI(nn.Module):
    def __init__(self):
        super().__init__();self.second_backbones=nn.ModuleDict()
        self.smsa_adapters=nn.ModuleDict({'0':nn.Identity(),'1':nn.Identity()})
        for key in ['0','1']:
            m=nn.Module();m.backbone=nn.Module();m.backbone.norm=nn.LayerNorm(768)
            m.backbone.num_register_tokens=4;m.fc=nn.Linear(768,4)
            self.second_backbones[key]=m
        self.route=nn.Linear(1536,2)
    def forward(self,images):
        cls=[self.second_backbones[k].backbone.norm(images[int(k)])[:,0] for k in ['0','1']]
        s=torch.stack([self.second_backbones[str(i)].fc(cls[i]) for i in range(2)],1)
        w=self.route(torch.cat(cls,1)).softmax(1)
        return (s*w.unsqueeze(-1)).sum(1),{}, {},w

mock=MockEI();live=LiveFrozenEIResidualDeMo(mock,head);live.train()
assert not mock.training and all(not p.requires_grad for p in mock.parameters())
mock_hash=tensor_hash(mock.state_dict().items())
images={i:torch.randn(4,1030,768) for i in range(2)}
out=live(images);nn.functional.cross_entropy(out['final_logits'],torch.arange(4)).backward()
assert all(p.grad is None for p in mock.parameters())
assert tensor_hash(mock.state_dict().items())==mock_hash
# Frozen readout reproduces the same simple fixture arithmetic and parameter freeze.
readout=FrozenEIReadout(mock.state_dict())
normalized=torch.stack([mock.second_backbones[str(i)].backbone.norm(images[i]).detach()[:,[0]+list(range(5,1029))] for i in range(2)],1)
with torch.no_grad():assert torch.equal(readout(normalized),mock(images)[0])
for invalid in [0,-.1,float('nan')]:
    try:ResidualDeMo(invalid)
    except ValueError:pass
    else:raise AssertionError('Invalid alpha accepted')
result={'state':'passed','kind':'CPU synthetic/mock; not real baseline evaluation',
    'alpha':cfg['alpha'],'all39_initial_gradients_nonzero_finite':True,'initial_gradient_norms':norms,
    'initial_max_abs_scaled_delta':correction,'input_and_base_gradients_None':True,
    'optimizer_coverage_exact':True,'BN_eval_batch1_invariance':True,
    'live_wrapper_keeps_mock_base_frozen_eval':True,'mock_base_state_unchanged':True,
    'cached_readout_mock_exact':True,'forward_uses_final_logits':True,
    'actual_server_smoke':'not_run_by_this_CPU_check'}
with (P/'cpu_checks_passed.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
