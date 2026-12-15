"""Export frozen PED-box logits for only the official MMC-AMD development roster."""

import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
ROI = REPRO / 'module3_ped_roi_vs_mirror_20261201'
MIRAGE = REPRO / 'module3_mirage_matched_readout_20261130'
SEG = REPRO / 'module3_oct_ped_localization_20261130'
VAL_SHA = 'f34aa5057fde07eada00489b521b400e15e83e8368ec81e777e21b28d376bc37'
CUDA_PY = Path('D:/anaconda3/python.exe')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def roster():
    annotation = REPRO.parent / 'datasplit/mmc-amd_val/anno.txt'
    assert digest(annotation) == VAL_SHA
    ids = [line.rsplit('\t', 1)[0] for line in annotation.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    groups = [sorted(record.split(',')[1].split()) for record in ids]
    paths = [path for group in groups for path in group]
    assert len(ids) == len(set(ids)) == 79 and len(paths) == 134
    assert all(Path(path).parts[0] == 'oct' and len(Path(path).parts) == 2 for path in paths)
    return ids, np.r_[0, np.cumsum([len(group) for group in groups])], paths


def resolve_files(root, paths):
    root = root.resolve(strict=True)
    resolved = [(root / path).resolve(strict=True) for path in paths]
    assert all(path.is_relative_to(root) and path.is_file() for path in resolved)
    return resolved


def segment(root):
    from cv2 import imdecode, connectedComponentsWithStats, IMREAD_GRAYSCALE, CC_STAT_AREA

    started = time.monotonic()
    _, _, paths = roster()
    files = resolve_files(root, paths)
    original = read_json(SEG / 'receipt.json')
    for name, expected in original['source_SHA256'].items():
        assert digest(SEG / name) == expected
    prior = read_json(ROI / 'boxes_receipt.json')
    assert digest(ROI / 'boxes.jsonl') == prior['boxes_SHA256']
    reference = json.loads((ROI / 'boxes.jsonl').read_text(encoding='utf-8').splitlines()[0])
    reference_file = resolve_files(root, [reference['path']])[0]
    original_image_hash = read_json(MIRAGE / 'extraction_receipt.json')['input_SHA256']
    assert digest(reference_file) == original_image_hash[reference['path']]
    probe = load_module('ped_dev_probe', SEG / 'probe.py')
    worker = probe.CudaWorker(CUDA_PY)

    def box(path):
        image = imdecode(np.fromfile(path, dtype=np.uint8), IMREAD_GRAYSCALE)
        assert image.ndim == 2
        _, mixture, _ = probe.segment(image, lambda im: worker.predict(0, im), lambda im: worker.predict(1, im))
        count, _, stats, _ = connectedComponentsWithStats((mixture == 3).astype(np.uint8), connectivity=8)
        if count == 1:
            return list(image.shape), None
        x, y, width, height, _ = map(int, stats[1:][stats[1:, CC_STAT_AREA].argmax()])
        return list(image.shape), [x, y, x + width, y + height]

    rows = []
    try:
        assert worker.metadata['before'] == original['before']
        assert box(reference_file) == (reference['shape'], reference['candidate'])
        for relative, path in zip(paths, files):
            shape, candidate = box(path)
            rows.append(dict(path=relative, sha256=digest(path), shape=shape, candidate=candidate))
    finally:
        runtime = worker.finish()
    assert runtime['before'] == runtime['after'] == original['before']
    with (HERE / 'boxes.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(boxes=rows, runtime=runtime, reference_box_exact=True,
                       seconds=time.monotonic() - started), handle, indent=2)
    print(f'Segmented {len(rows)} development OCT slices', flush=True)


def encode(root):
    started = time.monotonic()
    ids, offsets, paths = roster()
    boxes_file = HERE / 'boxes.json'
    rows = read_json(boxes_file)['boxes']
    assert [row['path'] for row in rows] == paths
    files = resolve_files(root, paths)
    assert all(digest(path) == row['sha256'] for row, path in zip(rows, files))
    module = load_module('ped_dev_regions', ROI / 'extract_regions.py')
    from extract import Image, MIRAGEWrapper, load_file, snapshot, torch

    model_plan = read_json(MIRAGE / 'protocol.json')
    state_file = MIRAGE / 'model.safetensors'
    assert digest(state_file) == model_plan['weights_SHA256']
    assert digest(MIRAGE / 'mirage_hf.py') == model_plan['code_SHA256']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MIRAGEWrapper().eval().requires_grad_(False)
    state = load_file(str(state_file))
    assert all(key.startswith('model.') for key in state)
    model.load_state_dict({key.removeprefix('model.'): value for key, value in state.items()}, strict=True)
    del state
    before = snapshot(model)
    assert before == read_json(ROI / 'feature_receipt.json')['weights_before']
    model.to('cuda')
    torch.cuda.reset_peak_memory_stats()
    weights = [module.overlap(r['candidate'], r['shape']).ravel() for r in rows]
    pooled = []
    with torch.inference_mode():
        for start in range(0, len(files), 8):
            pictures = []
            for path in files[start:start + 8]:
                with Image.open(path) as image:
                    pictures.append(np.array(image.resize((512, 512), Image.Resampling.BILINEAR).convert('L'), dtype=np.float32))
            batch = torch.from_numpy(np.stack(pictures)[:, None]).to('cuda') / 255.0
            tokens = model({'bscan': batch})
            assert tokens.shape == (len(pictures), 257, 768) and tokens.dtype == torch.float32
            weight = torch.from_numpy(np.stack(weights[start:start + 8]).astype(np.float32))[:, None].to('cuda')
            pooled.append(torch.einsum('brp,bpd->brd', weight, tokens[:, :-1])[:, 0].cpu().numpy())
    after = snapshot(model)
    assert after == before and all(not p.requires_grad and p.grad is None for p in model.parameters())
    slices = np.concatenate(pooled)
    features = np.stack([slices[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])]).astype(np.float64)
    has_box = np.array([r['candidate'] is not None for r in rows])
    with np.load(ROI / 'MIRAGE_PED_box_head.npz', allow_pickle=False) as head:
        logits = ((features - head['center']) / head['scale']) @ head['weights'].T + head['bias']
    assert logits.shape == (79, 4) and np.isfinite(logits).all()
    output = HERE / 'development79_ped_logits.npz'
    with output.open('xb') as handle:
        np.savez_compressed(handle, ids=ids, paths=paths, offsets=offsets, scores=logits,
                            with_box=[has_box[a:b].any() for a, b in zip(offsets[:-1], offsets[1:])])
    with (HERE / 'frozen_export_receipt.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(records=len(ids), slices=len(paths), weights_before=before, weights_after=after,
                       annotation_sha256=VAL_SHA, output_sha256=digest(output), boxes_sha256=digest(boxes_file),
                       weight_file_sha256=digest(state_file), head_sha256=digest(ROI / 'MIRAGE_PED_box_head.npz'),
                       device=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 1024**2,
                       seconds=time.monotonic() - started, model_updates=0, test_access=False), handle, indent=2)
    print('Exported fixed head logits for 79 development records', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('segment', 'encode'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    {'segment': segment, 'encode': encode}[args.stage](args.root)
