"""Small interface/gradient checks without an optimizer or parameter update."""
from pathlib import Path
import sys, json
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT/'reproduction/ei_module2_bag_consistent_revision_20261116')]
import torch
from torch import nn
from nets.ei_fusion import EIFusion
from nets.base_net import BaseNetWithFC
from bag_data import BagBatch
from bag_forward import BagMeanForward
from trainable_bag_forward import TrainableBagForward


class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.fc = nn.Linear(8, 8)
    def forward(self, x):
        return x + self.fc(x + x.mean(1, keepdim=True)).tanh()


class Backbone(nn.Module):
    def __init__(self):
        super().__init__(); self.patch = nn.Conv2d(3, 8, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, 8))
        self.blocks = nn.ModuleList([Block(), Block()]); self.norm = nn.LayerNorm(8)
    def prepare_tokens_with_masks(self, x):
        patch = self.patch(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls.expand(len(x), -1, -1), patch], dim=1)
    def forward_features(self, x):
        x = self.prepare_tokens_with_masks(x)
        for block in self.blocks: x = block(x)
        x = self.norm(x)
        return dict(x_norm_clstoken=x[:, 0], x_norm_regtokens=x[:, 1:1], x_norm_patchtokens=x[:, 1:])


torch.manual_seed(0); torch.set_num_threads(1)
def net(): return BaseNetWithFC(Backbone(), 8, 4, 'dinov2_b')
ei = EIFusion(4, 8, {'0':'dinov2_b','1':'dinov2_b'}, {'0':net(),'1':net()}, {'0':net(),'1':net()}, route_sup='ce').eval()
bags = tuple(torch.randn(k, 3, 2, 2) for k in (1, 2, 3))
b = BagBatch(('r0','r1','r2'), {0:torch.randn(3,1,3,2,2),1:torch.stack([x[0] for x in bags])[:,None]}, bags, torch.tensor([0,1,2]), (('a',),('b','c'),('d','e','f')), (0,0,0))
new = TrainableBagForward(ei)
def equal_outputs(a, z):
    assert torch.equal(a[0],z[0]) and torch.equal(a[3],z[3])
    for index in (1,2):
        for m in (0,1): assert torch.equal(a[index][m],z[index][m])
with torch.no_grad():
    equal_outputs(ei(b.anchors),new(b,'single'))
    old, od = BagMeanForward(ei)(b,'mean',True)
    fresh, fd = new(b,'mean',True)
    equal_outputs(old,fresh)
    assert torch.equal(od['pooled_OCT_CLS'],fd['pooled_OCT_CLS'])
    assert torch.equal(od['CFP_CLS'],fd['CFP_CLS'])
    assert torch.equal(fd['OCT_CLS_bags'][0][0],fd['pooled_OCT_CLS'][0])
    assert fd['candidate_mask'].sum().item()==6
before={n:v.clone() for n,v in ei.state_dict().items()}
ei.train(); a=new(b,'mean'); loss=sum(torch.nn.functional.cross_entropy(a[2][m],b.labels) for m in (0,1))+torch.nn.functional.cross_entropy(a[0],b.labels)
loss.backward(); grads={n:None if v.grad is None else v.grad.clone() for n,v in ei.named_parameters()}
assert all(v is not None and torch.isfinite(v).all() for v in grads.values() if v is not None)
ei.zero_grad(set_to_none=True)
cp=TrainableBagForward(ei,True); z=cp(b,'mean');equal_outputs(a,z)
(sum(torch.nn.functional.cross_entropy(z[2][m],b.labels) for m in (0,1))+torch.nn.functional.cross_entropy(z[0],b.labels)).backward()
for n,v in ei.named_parameters():
    if grads[n] is None: assert v.grad is None
    else: assert torch.equal(v.grad,grads[n]),n
assert all(torch.equal(v,before[n]) for n,v in ei.state_dict().items())
ei.zero_grad(set_to_none=True)
result=dict(status='PASS',single_native_exact=True,mean_reference_exact=True,ragged_mask=True,
            K1_identity=True,checkpoint_forward_and_gradient_exact=True,state_unchanged=True,
            optimizer_created=False,updates=0,device='CPU_SYNTHETIC')
with (HERE/'synthetic_check.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
