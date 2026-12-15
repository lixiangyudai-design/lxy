"""Extract one fixed pooled local readout and replay the sealed MIRAGE global output."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE / 'protocol.json').read_text())
PRIOR = HERE.parent / plan['prior_run']
sys.path.insert(0, str(PRIOR))
from extract import Image, MIRAGEWrapper, load_file, sha, snapshot, torch


def read_verified(path, expected):
    assert sha(path) == expected, path
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main(image_root):
    start = time.monotonic()
    previous_plan = read_verified(PRIOR / 'protocol.json', plan['prior_protocol_sha256'])
    previous = read_verified(PRIOR / 'extraction_receipt.json', plan['prior_extraction_receipt_sha256'])
    previous_file = PRIOR / 'mirage_embeddings.npz'
    assert sha(previous_file) == previous['output_SHA256']
    with np.load(previous_file, allow_pickle=False) as data:
        original = dict(data)
    ids, offsets, paths = (original[key] for key in ('ids', 'offsets', 'paths'))
    assert len(set(ids)) == 609 and len(set(paths)) == 950
    assert offsets[0] == 0 and offsets[-1] == 950
    assert np.array_equal(np.diff(offsets), original['counts']) and (np.diff(offsets) > 0).all()

    root = image_root.resolve(strict=True)
    weights = PRIOR / 'model.safetensors'
    assert sha(weights) == previous_plan['weights_SHA256']
    assert sha(PRIOR / 'mirage_hf.py') == previous_plan['code_SHA256']
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MIRAGEWrapper().eval().requires_grad_(False)
    state = load_file(str(weights))
    assert all(key.startswith('model.') for key in state)
    model.load_state_dict({key.removeprefix('model.'): value for key, value in state.items()}, strict=True)
    del state
    before = snapshot(model)
    assert before == previous['frozen_state_before_and_after_SHA256']
    model.to('cuda')

    pooled_slices, replay = [], []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for batch in range(0, len(paths), 8):
            photos = []
            for name in paths[batch:batch + 8]:
                path = (root / name).resolve(strict=True)
                assert path.is_relative_to(root) and sha(path) == previous['input_SHA256'][name], name
                with Image.open(path) as src:
                    photo = src.resize((512, 512), Image.Resampling.BILINEAR).convert('L')
                    photos.append(np.array(photo, dtype=np.float32))
            inputs = torch.from_numpy(np.stack(photos)[:, None]).to('cuda') / 255.0
            tokens = model({'bscan': inputs})
            assert tokens.shape == (len(photos), 257, 768)
            assert tokens.dtype == torch.float32 and torch.isfinite(tokens).all()
            globals_ = tokens[:, -1].cpu().numpy()
            np.testing.assert_array_equal(globals_, original['slices'][batch:batch + len(photos)])
            replay.append(globals_)
            pooled = tokens[:, :-1].topk(4, dim=1).values.mean(dim=1)
            pooled_slices.append(pooled.cpu().numpy())
            if (batch + 8) % 128 == 0 or batch + 8 >= len(paths):
                print(f'Checked {min(batch + 8, len(paths))}/{len(paths)} OCT slices', flush=True)
    after = snapshot(model)
    assert after == before and sha(weights) == previous_plan['weights_SHA256']
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not layer.training for layer in model.modules())

    def record_means(slices):
        return np.stack([slices[lo:hi].mean(0) for lo, hi in zip(offsets[:-1], offsets[1:])])

    replay_global = record_means(np.concatenate(replay))
    np.testing.assert_array_equal(replay_global, original['mean'])
    slices = np.concatenate(pooled_slices)
    local = record_means(slices)
    assert local.shape == (609, 768) and np.isfinite(local).all()
    assert not np.array_equal(local, replay_global)
    feature_file = HERE / 'local_features.npz'
    with feature_file.open('xb') as file:
        np.savez_compressed(file, ids=ids, offsets=offsets, counts=original['counts'],
                            slices=slices, mean=local, replay_global=replay_global)
    receipt = {
        'protocol_SHA256': sha(HERE / 'protocol.json'),
        'feature_file_SHA256': sha(feature_file),
        'prior_feature_SHA256': previous['output_SHA256'],
        'weights_SHA256': previous_plan['weights_SHA256'],
        'frozen_state_before_SHA256': before,
        'frozen_state_after_SHA256': after,
        'global_replay_exact': True,
        'verified_image_count': len(paths),
        'record_count': len(ids),
        'dtype': str(local.dtype),
        'device': torch.cuda.get_device_name(),
        'torch_version': torch.__version__,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
        'seconds': time.monotonic() - start,
        'official_test_read': False,
    }
    with (HERE / 'extraction_receipt.json').open('x', encoding='utf-8') as file:
        json.dump(receipt, file, indent=2)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
