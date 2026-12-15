"""Parameter-count-near control; same outer trust and route readout as referral."""
import torch
from torch import nn
from ei_bilinear_referral import EIBilinearReferral

class ConcatHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Linear(772,8)
        self.act=nn.GELU(approximate='none')
        self.output=nn.Linear(8,2)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,h,p):return self.output(self.act(self.hidden(torch.cat([h,p],1))))

class ConcatReferral(EIBilinearReferral):
    def __init__(self):
        nn.Module.__init__(self)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.cfp=ConcatHead();self.oct=ConcatHead()
