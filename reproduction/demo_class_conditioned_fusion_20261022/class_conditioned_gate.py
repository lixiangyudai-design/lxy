"""Class-specific reweighting of existing weighted DeMo expert blocks; no logit residual."""
import copy
import torch
from torch import nn

GROUPS=('cfp','oct','joint')

class ClassConditionedGroupGate(nn.Module):
    def __init__(self, seed=20261022):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net=nn.Sequential(nn.Linear(192,32),nn.GELU(),nn.Linear(32,12))
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self, fused):
        if fused.ndim!=2 or fused.shape[1]!=192:
            raise ValueError('Audited heads=1 layout required: CFP64,OCT64,Joint64')
        # FP32 softmax and exact all-ones initialization under outer BF16 autocast.
        with torch.autocast(device_type=fused.device.type,enabled=False):
            return self.net(fused.detach().float()).reshape(-1,4,3).softmax(-1)*3

class ClassConditionedReadout(nn.Module):
    def __init__(self, demo):
        super().__init__()
        if demo.heads!=1 or demo.dim!=64 or demo.classifier.weight.shape!=(4,192):
            raise ValueError('This experiment requires audited single-head DeMo64 checkpoint')
        self.gate=ClassConditionedGroupGate()
        self.frozen_bn=copy.deepcopy(demo.bottleneck).requires_grad_(False).eval()
        self.frozen_classifier=copy.deepcopy(demo.classifier).requires_grad_(False).eval()
        assert sum(p.numel() for p in self.gate.parameters())==6572

    def train(self,mode=True):
        super().train(mode);self.frozen_bn.eval();self.frozen_classifier.eval()
        return self

    def forward(self,fused,return_details=False):
        weights=self.gate(fused)
        blocks=fused.detach().float().reshape(-1,3,64)
        # Keep the exact original Bx192 readout shape in each call. Do not flatten
        # classes into B*4, which can change mixed-precision GEMM rounding.
        scores=[]
        for c in range(4):
            features=(blocks*weights[:,c,:,None]).flatten(1)
            all_scores=self.frozen_classifier(self.frozen_bn(features))
            scores.append(all_scores[:,c])
        logits=torch.stack(scores,dim=1)
        return (logits,weights) if return_details else logits
