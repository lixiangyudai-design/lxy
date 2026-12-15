"""Replay the two archived baselines and export the fixed RetFiner Test proposal."""

import csv
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image
import torch


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
RETFINER = REPRO / 'module3_retfiner_urfound_20261207'
ROI_DEV = REPRO / 'module3_ped_readout_current_m12_dev79_20261201'
ARCHIVE = REPRO / 'ei_current_m12_previous_m3_20261130'
ROOT = Path('D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData')
ROLE = 'formal_test79'
sys.path.insert(0, str(RETFINER))
if sys.executable.lower().startswith('d:\\anaconda3\\'):
    sys.path.append('D:/python/Lib/site-packages')
from extract_validation import annotation, state_digest
from upstream_vit import vit_base_patch16
from evaluate_validation import CLASSES, SEVEN, common, digest, mix, read_json
from score_development import MATRIX, rebuild_base


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def pair_flips(base, mixed):
    old, new = base.argmax(1), mixed.argmax(1)
    return (old != new) & np.isin(old, (2, 3)) & np.isin(new, (2, 3))


def region_rule(base, mixed, scores, present):
    old, new = base.argmax(1), mixed.argmax(1)
    rows = np.arange(len(base))
    margins = scores[rows, new] - scores[rows, old]
    veto = pair_flips(base, mixed) & (~present | (margins <= 0))
    return np.where(veto[:, None], base, mixed), veto


def slices_for(ids):
    groups = [sorted(rid.split(',', 1)[1].split()) for rid in ids]
    paths = [path for bag in groups for path in bag]
    assert all(Path(name).parent == Path('oct') for name in paths)
    return paths, np.r_[0, np.cumsum([len(bag) for bag in groups])]


def files_for(paths):
    root = ROOT.resolve(strict=True)
    files = [(root / name).resolve(strict=True) for name in paths]
    assert all(file.is_relative_to(root) and file.is_file() for file in files)
    return files


def reproduce_dev(plan):
    common.pin(RETFINER / 'roi_confirmation_protocol.json', plan['dev_region_rule_sha256'])
    roi_meta = common.read(ROI_DEV / 'frozen_export_receipt.json')
    prior = common.arrays(ROI_DEV / 'development79_ped_logits.npz', roi_meta['output_sha256'])
    records = [row for row in read_csv(RETFINER / 'confidence_veto_scores.csv') if row['cohort'] == 'current_development79']
    np.testing.assert_array_equal(prior['ids'], [row['record_id'] for row in records])
    base, mixed = [np.array([[float(row[f'{arm}_{label}']) for label in CLASSES] for row in records])
                   for arm in ('M1_M2', 'correction_calibrated')]
    final, veto = region_rule(base, mixed, prior['scores'], prior['with_box'])
    expected = [row for row in read_csv(RETFINER / 'roi_confirmation_final_scores.csv') if row['cohort'] == 'current_development79']
    assert [row['record_id'] for row in expected] == [row['record_id'] for row in records]
    np.testing.assert_array_equal(final, [[float(row[label]) for label in CLASSES] for row in expected])
    assert veto.sum() == 3 and (final.argmax(1) == [CLASSES.index(row['truth']) for row in records]).sum() == 71


def baseline(plan):
    test_anno = REPRO.parent / 'datasplit/mmc-amd_test/anno.txt'
    common.pin(test_anno, plan['annotation_sha256'])
    roster = annotation(test_anno)
    pack = common.arrays(MATRIX / 'verified_remote/formal_test79.npz', plan['archived_cache_sha256'])
    known = [row for row in read_csv(common.pin(ARCHIVE / 'per_record.csv', plan['archived_baseline_scores_sha256'])) if row['split'] == ROLE]
    assert len(known) == len(roster) == 79 and len(set(roster)) == 79
    assert list(roster) == pack['ids'].tolist() == [row['record_id'] for row in known]
    np.testing.assert_array_equal(list(roster.values()), pack['labels'])
    np.testing.assert_array_equal(pack['labels'], [CLASSES.index(row['truth']) for row in known])
    original, m12 = pack['plain_single'], rebuild_base(common.branch(pack, True))[0]
    for arm, scores, n in [('original_EI', original, 66), ('current_M1_M2', m12, 68)]:
        np.testing.assert_array_equal(scores, [[float(row[f'{arm}_{c}_logit']) for c in CLASSES] for row in known])
        assert (scores.argmax(1) == pack['labels']).sum() == n
    return pack, original.astype(np.float64), m12.astype(np.float64)


def retfiner_features(plan, files, offsets):
    path = common.pin(RETFINER / 'RetFiner_UrFound.pth', plan['retfiner_checkpoint_sha256'])
    common.pin(RETFINER / 'upstream_vit.py', plan['retfiner_vit_source_sha256'])
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('head.weight', 'head.bias'):
        checkpoint.pop(key)
    model = vit_base_patch16(img_size=224, num_classes=0, representation_method='cls_token').eval().requires_grad_(False)
    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    before = state_digest(model)
    assert before == read_json(RETFINER / 'validation_extraction_receipt.json')['state_before_and_after']
    model = model.to('cuda')
    norm_mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    norm_std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    features = []
    with torch.inference_mode():
        for index in range(0, len(files), 16):
            imgs = []
            for path in files[index:index+16]:
                with Image.open(path) as img:
                    imgs.append(np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR).convert('L')))
            tensor = torch.from_numpy(np.stack(imgs)[:, None]).to(device='cuda', dtype=torch.float32) / 255.
            values = model.forward_features((tensor - norm_mean) / norm_std)
            assert values.shape == (len(imgs), 768) and torch.isfinite(values).all()
            features.append(values.cpu().numpy())
    assert before == state_digest(model) and not any(p.grad is not None for p in model.parameters())
    rows = np.concatenate(features)
    result = np.stack([rows[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])]).astype(np.float64)
    return result, before


def main():
    start = monotonic()
    plan = common.read(HERE / 'protocol.json')
    fit = common.read(RETFINER / 'correction_sealed_fit.json', plan['sealed_fit_sha256'])
    assert fit['chosen']['weight'] == plan['retfiner_weight'] == 0.48 and not fit['evaluation_labels_used_to_select']
    reproduce_dev(plan)
    pack, original, base = baseline(plan)
    paths, offsets = slices_for(pack['ids'])
    np.testing.assert_array_equal(offsets, pack['offsets'])
    assert len(paths) == 131
    files = files_for(paths)
    features, state_sha = retfiner_features(plan, files, offsets)
    head = common.arrays(RETFINER / 'validation_readout.npz', plan['retfiner_head_sha256'])
    assert tuple(head['classes']) == CLASSES
    extra = ((features - head['scaler_mean']) / head['scaler_scale']) @ head['coef'].T + head['intercept']
    mixed = mix(base, extra, plan['retfiner_weight'])
    shortlist = pair_flips(base, mixed)
    destination = HERE / 'frozen_proposals.npz'
    with destination.open('xb') as stream:
        np.savez_compressed(stream, ids=pack['ids'], labels=pack['labels'], paths=paths, offsets=offsets,
                            original=original, base=base, retfiner=extra, mixed=mixed, shortlist=shortlist)
    write_json(HERE / 'proposal_receipt.json', dict(records=len(shortlist), slices=len(paths),
        pair_candidates=int(shortlist.sum()), development_replay_exact=True, two_baselines_exact=True,
        frozen_state_before_after=state_sha, seconds=monotonic()-start, device=torch.cuda.get_device_name(),
        input_sha256=common.HASHES, output_sha256=digest(destination)))
    print(f'Frozen RetFiner proposals for {len(shortlist)} records; {shortlist.sum()} PCV/wet AMD disagreements need confirmation.')


if __name__ == '__main__':
    main()
