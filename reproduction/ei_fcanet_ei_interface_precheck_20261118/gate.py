"""Isolated OCT Patch gate; original EI and author implementation stay unchanged."""
import torch
from torch import nn
from FcaNet_layer import MultiSpectralAttentionLayer

class OCTFrequencyGate(nn.Module):
    def __init__(self, method, dim=768, grid=(32,32), reduction=16):
        super().__init__()
        assert method in ['top1','top16']
        self.dim=dim;self.grid=tuple(grid);self.method=method
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.author=MultiSpectralAttentionLayer(dim,*self.grid,reduction=reduction,freq_sel_method=method)
            nn.init.zeros_(self.author.fc[2].weight)
        self.last_metadata=None

    def forward(self, patches):
        b,n,d=patches.shape;h,w=self.grid
        assert n==h*w and d==self.dim,(patches.shape,self.grid,self.dim)
        spatial=patches.transpose(1,2).reshape(b,d,h,w)
        with torch.autocast(device_type=patches.device.type,enabled=False):
            descriptor=self.author.dct_layer(spatial.float())
            gain=2*self.author.fc(descriptor)
        gain=gain.to(patches.dtype).view(b,1,d)
        out=patches*gain
        self.last_metadata=dict(input_shape=list(patches.shape),descriptor_shape=list(descriptor.shape),
            gain_shape=list(gain.shape),input_dtype=str(patches.dtype),descriptor_dtype=str(descriptor.dtype),
            gain_min=float(gain.detach().min()),gain_max=float(gain.detach().max()),
            finite=bool(torch.isfinite(out.detach()).all()),exact_identity=bool(torch.equal(out.detach(),patches.detach())))
        return out
