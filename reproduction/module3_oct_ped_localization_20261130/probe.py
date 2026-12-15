"""Zero-training transfer check of the released two-stage OCT segmentation."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import zoom
from torchvision.transforms.functional import to_tensor

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / 'upstream'
REPRO = HERE.parent
sys.path.insert(0, str(UPSTREAM))
from pytorch_unet import UNet
from utils import find_largest_component, flatten_oct_image, max_column_thickness, reverse_flatten_oct_image, zero_above

CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
SOURCES = {
    'upstream/pytorch_unet.py': 'f9a83ed1264041dc0eca7a0de6b9c3bcb257e1dc4eb6b92c7905a7ee60ce7c65',
    'upstream/utils.py': '1f70ec8e5aaa85aeed1bf0f7356a4dce1dd72fce58ac1e55a32e88b8a4f4a39f',
    'upstream/test_nsr_rpe_srf.py': 'b668f2118105baad09909035f881849473608de6e5e86efbaa9d7142fb5493cc',
    'upstream/test_irf_srf_ped.py': '8840c3b66fd78a17ed94122de65e72d91aca79ad6303fc3d470f377523e890cc',
    'upstream/model_nsr_rpe_srf': 'f06d396a0bfad544bb98e76dcd73eabc9a9ceebd5d03f1753a705ba49482c74b',
    'upstream/model_irf_srf_ped': 'eed250f507f9f07556eeec09a7876d07cb5f8b6f0cbc932779012679b508a266',
    '../ei_oct_cross_layer_cls_20261119/server_results/cuda_run/fit390.npz':
        '204c5e672fc4ef35c85ff7e2579bec712c48a7fb77ea43f492ef982288b6f35a',
    '../ei_correction_calibration_protocol_20261118/split_execution.json':
        '1e6627a769e72218dfdeab8d6cb46bc46937b92e1135c108f193fac7f4a80aaa',
    '../module3_mirage_matched_readout_20261130/extraction_receipt.json':
        '7b029a52adea359004a494922e6984ebbf915f0132e89e71911783f4481d89fc',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def frozen_hash(net):
    h = hashlib.sha256()
    for key, tensor in net.state_dict().items():
        h.update(key.encode())
        h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_model(name):
    model = UNet(n_class=4, f_size=32)
    state = torch.load(UPSTREAM / name, map_location='cpu', weights_only=True)
    model_keys = set(model.state_dict())
    unused = set(state) - model_keys
    # The author CLI ignores the checkpoint's second decoder, which UNet.forward never constructs.
    assert len(unused) == 26 and all(key.startswith('decoder_2.') for key in unused)
    assert model_keys <= set(state) and len(model_keys) == 56
    model.load_state_dict({key: state[key] for key in sorted(model_keys)}, strict=True)
    return model.eval().requires_grad_(False)


def predict(image, model):
    x = to_tensor(image)[None].to(torch.float32)
    std = x.std(dim=(1, 2, 3), keepdim=True)
    assert torch.isfinite(std).all() and (std > 0).all()
    logits = model((x - x.mean(dim=(1, 2, 3), keepdim=True)) / std)
    assert logits.shape == (1, 4, *image.shape) and torch.isfinite(logits).all()
    return logits.softmax(dim=1).argmax(1)[0].numpy().astype(np.uint8)


def segment(image, predict_layer, predict_fluid):
    h, w = image.shape
    resized = zoom(image, (512 / h, 512 / w), order=3) if (h, w) != (512, 512) else image
    layers = predict_layer(resized)
    if (h, w) != (512, 512):
        layers = zoom(layers, (h / 512, w / 512), order=0)
    assert layers.shape == image.shape and (layers > 0).any()
    mask = find_largest_component(layers > 0)
    masked_image = zero_above(image.copy(), mask)
    if w != 512:
        masked_image = zoom(masked_image, (1, 512 / w), order=3)
        mask = zoom(mask, (1, 512 / w), order=0)
    flattened = flatten_oct_image(masked_image, mask, 384, reference_row=204, margin=20)
    assert flattened.shape == (224, 512), flattened.shape
    fluids = predict_fluid(flattened)
    recovered = reverse_flatten_oct_image(fluids, mask, 384, reference_row=204, margin=20)
    if w != 512:
        recovered = zoom(recovered, (1, w / 512), order=0)
    assert recovered.shape == image.shape and np.isin(recovered, (0, 1, 2, 3)).all()
    return layers, recovered.astype(np.uint8), max_column_thickness(mask) > 224


def select_training_roster():
    with np.load(REPRO / 'ei_oct_cross_layer_cls_20261119/server_results/cuda_run/fit390.npz',
                 allow_pickle=False) as archive:
        ids = archive['ids'].tolist()
        labels = archive['labels'].tolist()
    split = json.loads((REPRO / 'ei_correction_calibration_protocol_20261118/split_execution.json').read_text(
        encoding='utf-8-sig'))
    assert ids == split['upstream_ids'] and len(set(ids)) == 390
    assert np.bincount(labels).tolist() == [99, 12, 92, 187]
    ranked = sorted((hashlib.sha256(rid.encode('utf-8')).hexdigest(), rid, truth)
                    for rid, truth in zip(ids, labels))
    chosen = [r for c in range(4) for r in [r for r in ranked if r[2] == c][:6]]
    assert len(chosen) == 24
    return sorted(chosen)


def describe(image, layers, fluids):
    h, w = image.shape
    ped = fluids == 3
    area = int(ped.sum())
    cols = np.flatnonzero(ped.any(0))
    rows = np.flatnonzero(ped.any(1))
    num, _, stats, _ = cv2.connectedComponentsWithStats(ped.astype(np.uint8), connectivity=8)
    measured = {
        'height': h, 'width': w, 'rpe_pixels': int((layers == 2).sum()),
        'rpe_column_coverage': float((layers == 2).any(0).mean()),
        'ped_pixels': area, 'ped_fraction': area / (h*w),
        'ped_components': num-1,
        'largest_ped_component_fraction': int(stats[1:, cv2.CC_STAT_AREA].max()) / area if area else None,
        'ped_bbox_height_px': int(rows[-1] - rows[0] + 1) if area else None,
        'ped_bbox_width_px': int(cols[-1] - cols[0] + 1) if area else None,
        'ped_in_first_or_last_5pct_of_columns_fraction':
            float((ped[:, :max(1,w//20)].sum() + ped[:, -max(1,w//20):].sum()) / area) if area else None,
        'ped_in_stage1_retina_fraction': float((ped & (layers > 0)).sum()/area) if area else None,
        'irf_pixels': int((fluids == 1).sum()), 'srf_pixels': int((fluids == 2).sum()),
    }
    return measured


def draw_contact_sheet(panels):
    width, height = 512, 265
    canvas = Image.new('RGB', (width * 3, height * 4), '#f3f4f6')
    for i, (tag, original, fluid) in enumerate(panels):
        x, y = (i % 3) * width, (i // 3) * height
        original = Image.fromarray(original).convert('RGB')
        rgb = np.array(original)
        mask = fluid == 3
        rgb[mask] = (0.5 * rgb[mask] + 0.5 * np.array([255, 75, 0])).astype(np.uint8)
        pair = [original, Image.fromarray(rgb)]
        for col, tile in enumerate(pair):
            tile.thumbnail((width//2-8, height-28), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x + col * (width//2) + 4, y + 22))
        ImageDraw.Draw(canvas).text((x+5,y+4), tag + ' | original and PED overlay', fill='#17202a')
    return canvas


class CudaWorker:
    def __init__(self, python):
        self.process = subprocess.Popen([str(python), '-B', '-u', str(HERE / 'cuda_forward.py')],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=HERE)
        self.metadata = json.loads(self.process.stdout.readline())

    def predict(self, index, image):
        height, width = image.shape
        header = json.dumps([index, height, width, str(image.dtype)]).encode() + b'\n'
        self.process.stdin.write(header)
        self.process.stdin.write(image.tobytes())
        self.process.stdin.flush()
        data = self.process.stdout.read(height * width)
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width).copy()

    def finish(self):
        self.process.stdin.close()
        self.metadata.update(json.loads(self.process.stdout.readline()))
        self.process.stdout.close()
        assert self.process.wait(timeout=30) == 0
        return self.metadata


def main(image_root, cuda_python=None):
    start = time.monotonic()
    for name, expected in SOURCES.items():
        assert digest(HERE / name) == expected, name
    previous = json.loads((REPRO / 'module3_mirage_matched_readout_20261130/extraction_receipt.json').read_text())
    torch.set_num_threads(4)
    worker = CudaWorker(cuda_python) if cuda_python else None
    if worker:
        functions = [lambda im: worker.predict(0, im), lambda im: worker.predict(1, im)]
    else:
        models = [load_model(name) for name in ('model_nsr_rpe_srf','model_irf_srf_ped')]
        before = [frozen_hash(m) for m in models]
        functions = [lambda im: predict(im, models[0]), lambda im: predict(im, models[1])]
    rows, panels, masks = [], [], {}
    root = image_root.resolve(strict=True)
    for i, (_, rid, truth) in enumerate(select_training_roster(), 1):
        name = sorted(rid.split(',')[1].split())[0]
        path = (root / name).resolve(strict=True)
        assert path.is_relative_to(root) and digest(path) == previous['input_SHA256'][name], name
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        assert image is not None and image.ndim == 2 and image.std() > 0
        tag = f'B{i:02d}'
        row = dict(sample=tag, record_id=rid, oct_path=name, disease_label=CLASSES[truth],
                   image_SHA256=previous['input_SHA256'][name], status='PASS', error='')
        try:
            with torch.inference_mode():
                layers, fluid, vertical_resize = segment(image, *functions)
            row.update(vertical_resize=vertical_resize, **describe(image, layers, fluid))
            masks[tag+'_layers'], masks[tag+'_fluids'] = layers, fluid
            panels.append((tag, image, fluid))
        except (AssertionError, ValueError, cv2.error) as exc:
            row.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
        print(tag, image.shape, row['status'], row.get('ped_pixels'), flush=True)

    if worker:
        metadata = worker.finish()
    else:
        assert all(not layer.training for m in models for layer in m.modules())
        assert all(not p.requires_grad and p.grad is None for m in models for p in m.parameters())
        metadata = dict(before=before, after=[frozen_hash(m) for m in models], device='cpu',
                        torch_version=torch.__version__)
    assert metadata['before'] == metadata['after']
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / 'localization.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / 'masks_original_resolution.npz').open('xb') as f:
        np.savez_compressed(f, **masks)
    for i in range(0, len(panels), 12):
        with (HERE / f'overlays_{i//12+1}.png').open('xb') as f:
            draw_contact_sheet(panels[i:i+12]).save(f, format='PNG')
    receipt = dict(source_commit='9b3d8da0d45dde6a0085bd5650a14928eaed84cf',
                   source_SHA256=SOURCES, roster='fit390; lowest SHA-256 by class, 6 records each, sorted first OCT',
                   checkpoint_keys_used=56, unused_decoder_2_keys_per_checkpoint=26,
                   records=len(rows), technical_success=len(panels),
                   ped_nonempty=sum(r.get('ped_pixels',0)>0 for r in rows),
                   clinical_masks_available=False, labels_used_in_segmentation=False,
                   test_access=False, trained_parameters=0, **metadata, seconds=time.monotonic()-start)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image_root', type=Path)
    parser.add_argument('--cuda-python', type=Path)
    args = parser.parse_args()
    main(args.image_root, args.cuda_python)
