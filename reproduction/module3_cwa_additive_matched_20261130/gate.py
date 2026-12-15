"""Write an image-guided local residual into OCT spatial tokens."""
import hashlib
import importlib.util
from pathlib import Path

import torch

source = Path(__file__).resolve().parents[1] / 'module3_cwa_matched_20261130' / 'gate.py'
assert hashlib.sha256(source.read_bytes()).hexdigest() == '659edc014ca1797eab8bd58a76e8aaf6d831e9a811537bedbd5f2df31cff026b'
spec = importlib.util.spec_from_file_location('cwa_previous_gate', source)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
structural_guide = previous.structural_guide


class GuidedGate(previous.GuidedGate):
    def forward(self, tokens, guide):
        assert tokens.shape[1:] == (1030, 768) and guide.shape == (len(tokens), 2, 32, 32)
        with torch.autocast(tokens.device.type, enabled=False):
            if self.shifted:
                guide = guide.roll((16, 16), dims=(-2, -1))
            residual = self.project(self.depthwise(guide)).flatten(2).transpose(1, 2)
            patch = (tokens[:, 5:1029].float() + residual).to(tokens.dtype)
        return torch.cat((tokens[:, :5], patch, tokens[:, 1029:]), dim=1)
