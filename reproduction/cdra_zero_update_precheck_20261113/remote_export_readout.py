"""Export six original tensors on remote CPU only; no model build or forward."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8388608), b''):
            h.update(block)
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    reference = ROOT / 'reproduction/nkm_ei_integration_resume_20261103/resume_protocol.json'
    ref = json.loads(reference.read_text(encoding='utf-8-sig'))
    checkpoint = Path(ref['base_checkpoint'])
    before = sha(checkpoint)
    assert before == ref['base_checkpoint_sha256']
    tensors = torch.load(checkpoint, map_location='cpu', weights_only=True)
    names = {
        'cfp_W': 'second_backbones.0.fc.weight', 'cfp_b': 'second_backbones.0.fc.bias',
        'oct_W': 'second_backbones.1.fc.weight', 'oct_b': 'second_backbones.1.fc.bias',
        'route_W': 'route.weight', 'route_b': 'route.bias',
    }
    out = {}
    info = {}
    for name, key in names.items():
        value = tensors[key].detach().cpu().contiguous()
        assert value.dtype == torch.float32 and torch.isfinite(value).all()
        out[name] = value.numpy().copy()
        info[key] = {'shape': list(value.shape), 'sha256': hashlib.sha256(out[name].tobytes()).hexdigest()}
    target = HERE / 'current_readout_state.npz'
    with target.open('xb') as f:
        np.savez_compressed(f, **out)
    after = sha(checkpoint)
    assert after == before and not torch.cuda.is_initialized()
    train = ROOT / 'reproduction/nkm_single_screen_20261103/current_train_CLS.npz'
    result = dict(base_checkpoint=str(checkpoint), base_checkpoint_sha256=before,
                  checkpoint_unchanged=True, readout_sha256=sha(target), tensors=info,
                  current_train_features=str(train), current_train_sha256=sha(train),
                  model_construction=False, model_forward=False, GPU_used=False,
                  optimizer_instances=0, parameter_updates=0, no_Test=True)
    with (HERE / 'readout_export_receipt.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
