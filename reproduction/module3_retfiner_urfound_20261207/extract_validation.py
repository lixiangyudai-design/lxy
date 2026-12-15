"""Extract frozen RetFiner-UrFound features from the existing non-Test rosters."""

import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image
import torch

if sys.executable.lower().startswith('d:\\anaconda3\\'):
    sys.path.append('D:/python/Lib/site-packages')
from upstream_vit import vit_base_patch16


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
PROJECT = REPRO.parent
IMAGE_ROOT = Path('D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData')
CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
PLAN = HERE / 'validation_protocol.json'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def annotation(path):
    y = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            rid, label = line.rsplit('\t', 1)
            if rid in y:
                assert y[rid] == CLASSES.index(label)
            y[rid] = CLASSES.index(label)
    return y


def state_digest(net):
    result = hashlib.sha256()
    for key, value in net.state_dict().items():
        result.update(key.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main():
    start_time = monotonic()
    plan = read_json(PLAN)
    train = PROJECT / 'datasplit/mmc-amd_train_balance/anno.txt'
    development = PROJECT / 'datasplit/mmc-amd_val/anno.txt'
    split_list = REPRO / 'ei_correction_calibration_protocol_20261118/split_execution.json'
    weights = HERE / 'RetFiner_UrFound.pth'
    code = HERE / 'upstream_vit.py'
    for path, key in [(development, 'development'), (split_list, 'split'), (weights, 'checkpoint'), (code, 'source')]:
        assert digest(path) == plan[f'{key}_sha256'], path
    historical = read_json(split_list)
    train_labels, current_labels = annotation(train), annotation(development)
    assert len(train_labels) == 610 and not set(train_labels).intersection(current_labels)
    groups = {k: current_labels if k == 'current_development79' else historical[k] for k in plan['roles']}
    assert all(len(group) == plan['roles'][role] for role, group in groups.items())
    ids = [rid for group in groups.values() for rid in group]
    assert len(set(ids)) == len(ids) == 688
    labels = np.array([(current_labels if role == 'current_development79' else train_labels)[rid]
                       for role, group in groups.items() for rid in group])
    slices = [sorted(rid.split(',', 1)[1].split()) for rid in ids]
    paths = [name for group in slices for name in group]
    offsets = np.r_[0, np.cumsum([len(group) for group in slices])]
    root = IMAGE_ROOT.resolve(strict=True)
    assert all(Path(name).parent == Path('oct') and Path(name).suffix.lower() in ('.png', '.jpg', '.jpeg') for name in paths)
    files = [(root / name).resolve(strict=True) for name in paths]
    assert all(path.is_file() and path.is_relative_to(root) for path in files)
    assert len(paths) == 1084

    prior_receipt = REPRO / 'module3_mirage_matched_readout_20261130/extraction_receipt.json'
    hashes = read_json(prior_receipt)['input_SHA256']
    prior_image_matches = 0
    for name, path in dict(zip(paths, files)).items():
        if name in hashes:
            assert digest(path) == hashes[name], name
            prior_image_matches += 1
    assert prior_image_matches == 950

    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(weights, map_location='cpu', weights_only=True)
    for name in ('head.weight', 'head.bias'):
        state.pop(name)
    model = vit_base_patch16(img_size=224, num_classes=0, representation_method='cls_token').eval().requires_grad_(False)
    model.load_state_dict(state, strict=True)
    del state
    pre = state_digest(model)
    model = model.to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    features = []
    batch_size = 16 if device.type == 'cuda' else 8
    with torch.inference_mode():
        for index in range(0, len(files), batch_size):
            images = []
            for path in files[index:index + batch_size]:
                with Image.open(path) as img:
                    images.append(np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR).convert('L')))
            value = torch.from_numpy(np.stack(images)[:, None]).to(device=device, dtype=torch.float32) / 255.
            result = model.forward_features((value - mean) / std)
            assert result.shape == (len(images), 768) and torch.isfinite(result).all()
            features.append(result.cpu().numpy())
            if (index + batch_size) % 128 == 0 or index + batch_size >= len(files):
                print(f'{min(index + batch_size, len(files))}/{len(files)} OCT slices', flush=True)
    per_slice = np.concatenate(features)
    means = np.stack([per_slice[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])])
    assert state_digest(model) == pre and digest(weights) == plan['checkpoint_sha256']
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    output = HERE / 'validation_features.npz'
    with output.open('xb') as stream:
        np.savez_compressed(stream, ids=ids, paths=paths, offsets=offsets, labels=labels, features=means,
                            split=[role for role, group in groups.items() for _ in group])
    receipt = dict(checkpoint_sha256=digest(weights), source_sha256=digest(code), protocol_sha256=digest(PLAN),
                   train_annotation_sha256=digest(train), development_annotation_sha256=digest(development),
                   split_sha256=digest(split_list), features_sha256=digest(output), records=len(ids), slices=len(paths),
                   prior_image_hash_matches=prior_image_matches, state_before_and_after=pre, trained_parameters=0,
                   device=str(device), device_name=torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU',
                   torch_version=torch.__version__, seconds=monotonic() - start_time, formal_test_access=False)
    with (HERE / 'validation_extraction_receipt.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
