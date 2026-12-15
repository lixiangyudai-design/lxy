"""Run just the two author U-Nets using the already installed CUDA environment."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent / 'upstream'
sys.path.insert(0, str(ROOT))
from pytorch_unet import UNet


def load_model(name):
    model = UNet(n_class=4, f_size=32)
    state = torch.load(ROOT / name, map_location='cpu', weights_only=True)
    keys = set(model.state_dict())
    extra = set(state) - keys
    assert len(keys) == 56 and keys <= set(state)
    assert len(extra) == 26 and all(key.startswith('decoder_2.') for key in extra)
    model.load_state_dict({key: state[key] for key in keys}, strict=True)
    return model.eval().requires_grad_(False).to('cuda')


def verify(models):
    import hashlib
    state = []
    for model in models:
        assert all(not layer.training for layer in model.modules())
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        digest = hashlib.sha256()
        for key, tensor in model.state_dict().items():
            digest.update(key.encode())
            digest.update(tensor.cpu().contiguous().numpy().tobytes())
        state.append(digest.hexdigest())
    return state


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = [load_model(name) for name in ('model_nsr_rpe_srf', 'model_irf_srf_ped')]
    before = verify(models)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    stdout.write((json.dumps(dict(before=before, device=torch.cuda.get_device_name(),
                                 torch_version=torch.__version__)) + '\n').encode())
    stdout.flush()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        while header := stdin.readline():
            index, height, width, dtype = json.loads(header)
            assert index in (0, 1) and (height, width) in ((512,512), (224,512))
            assert dtype in ('uint8', 'float32')
            value_type = np.dtype(dtype)
            raw = stdin.read(height * width * value_type.itemsize)
            data = np.frombuffer(raw, dtype=value_type).reshape(1, 1, height, width).copy()
            x = torch.from_numpy(data).to('cuda', dtype=torch.float32)
            if dtype == 'uint8':
                x = x / 255.0
            std = x.std(dim=(1,2,3), keepdim=True)
            assert torch.isfinite(std).all() and (std > 0).all()
            logits = models[index]((x - x.mean(dim=(1,2,3), keepdim=True)) / std)
            assert logits.shape == (1, 4, height, width) and torch.isfinite(logits).all()
            mask = logits.softmax(1).argmax(1)[0].to(dtype=torch.uint8, device='cpu').numpy()
            stdout.write(mask.tobytes())
            stdout.flush()
    after = verify(models)
    assert after == before
    stdout.write((json.dumps(dict(after=after, peak_allocated_bytes=torch.cuda.max_memory_allocated())) + '\n').encode())
    stdout.flush()


if __name__ == '__main__':
    main()
