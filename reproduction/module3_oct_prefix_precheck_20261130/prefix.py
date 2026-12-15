"""Zero-init parallel prefix attention for a frozen DINOv2 attention block."""
import torch
from torch import nn
from torch.nn import functional as F


class OCTPrefix(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        assert dim % heads == 0
        self.prefix = nn.Parameter(torch.empty(2, dim))
        self.gate = nn.Parameter(torch.zeros(heads))
        nn.init.normal_(self.prefix, std=0.02)

    def hook(self, attention, inputs, output):
        tokens = inputs[0]
        _, _, dim = tokens.shape
        heads = attention.num_heads
        width = dim // heads
        assert output.shape == tokens.shape and self.prefix.shape == (2, dim)
        assert heads == len(self.gate)
        weight = attention.qkv.weight
        bias = attention.qkv.bias
        q_bias = None if bias is None else bias[:dim]
        kv_bias = None if bias is None else bias[dim:]
        query = F.linear(tokens[:, 0], weight[:dim], q_bias).reshape(-1, heads, width)
        memory = F.linear(self.prefix, weight[dim:], kv_bias).reshape(2, 2, heads, width)
        keys, values = memory.unbind(1)
        scores = torch.einsum('bhd,khd->bhk', query.float(), keys.float()) * attention.scale
        value = torch.einsum('bhk,khd->bhd', scores.softmax(-1), values.float())
        gated = value * self.gate.tanh().unsqueeze(-1)
        residual = F.linear(gated.flatten(1).to(output.dtype), attention.proj.weight).to(output.dtype)
        return torch.cat((output[:, :1] + residual.unsqueeze(1), output[:, 1:]), dim=1)
