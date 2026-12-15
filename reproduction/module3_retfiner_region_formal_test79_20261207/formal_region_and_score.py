"""Confirm the sealed formal-Test candidates and evaluate the three locked arms."""

import importlib.util
import sys
from time import monotonic

import numpy as np
from PIL import Image
import torch

from formal_retfiner import (CLASSES, HERE, REPRO, ROLE, ROI_DEV, SEVEN, common, digest,
                             files_for, pair_flips, read_json, region_rule, slices_for, write_csv, write_json)
import cv2


ROI = REPRO / 'module3_ped_roi_vs_mirror_20261201'
MIRAGE = REPRO / 'module3_mirage_matched_readout_20261130'
SEG = REPRO / 'module3_oct_ped_localization_20261130'
sys.path.insert(0, str(MIRAGE))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def segment(files):
    original_receipt = common.read(SEG / 'receipt.json')
    for path, sha in original_receipt['source_SHA256'].items():
        common.pin(SEG / path, sha)
    probe = load_module('retfiner_formal_ped_probe', SEG / 'probe.py')
    worker = probe.CudaWorker('D:/anaconda3/python.exe')
    rows = []
    try:
        assert worker.metadata['before'] == original_receipt['before']
        for path in files:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            assert img is not None and img.ndim == 2
            _, fluid, _ = probe.segment(img, lambda x: worker.predict(0, x), lambda x: worker.predict(1, x))
            count, _, stats, _ = cv2.connectedComponentsWithStats((fluid == 3).astype(np.uint8), connectivity=8)
            box = None
            if count > 1:
                x, y, w, h, _ = map(int, stats[1:][stats[1:, cv2.CC_STAT_AREA].argmax()])
                box = [x, y, x + w, y + h]
            rows.append(dict(shape=list(img.shape), candidate=box, file_sha256=digest(path)))
    finally:
        meta = worker.finish()
    assert meta['before'] == meta['after'] == original_receipt['before']
    return rows, meta


def encode(files, rows, offsets, plan):
    original = load_module('retfiner_formal_mirage', MIRAGE / 'extract.py')
    regional = load_module('retfiner_formal_overlap', ROI / 'extract_regions.py')
    source = common.read(MIRAGE / 'protocol.json')
    weights = common.pin(MIRAGE / 'model.safetensors', source['weights_SHA256'])
    common.pin(MIRAGE / 'mirage_hf.py', source['code_SHA256'])
    head = common.arrays(ROI / 'MIRAGE_PED_box_head.npz', plan['region_head_sha256'])
    assert plan['region_head_sha256'] == common.read(ROI_DEV / 'frozen_export_receipt.json')['head_sha256']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = original.MIRAGEWrapper().eval().requires_grad_(False)
    state = original.load_file(str(weights))
    assert all(key.startswith('model.') for key in state)
    model.load_state_dict({key.removeprefix('model.'): value for key, value in state.items()}, strict=True)
    del state
    before = original.snapshot(model)
    assert before == common.read(ROI / 'feature_receipt.json')['weights_before']
    model.to('cuda')
    spatial_weights = [regional.overlap(row['candidate'], row['shape']).ravel() for row in rows]
    spatial = []
    with torch.inference_mode():
        for start in range(0, len(files), 8):
            imgs = []
            for path, row in zip(files[start:start+8], rows[start:start+8]):
                assert digest(path) == row['file_sha256']
                with Image.open(path) as img:
                    imgs.append(np.asarray(img.resize((512, 512), Image.Resampling.BILINEAR).convert('L'), dtype=np.float32))
            values = torch.from_numpy(np.stack(imgs)[:, None]).to('cuda') / 255.
            tokens = model({'bscan': values})
            assert tokens.shape == (len(imgs), 257, 768) and tokens.dtype == torch.float32
            weight = torch.from_numpy(np.stack(spatial_weights[start:start+8]).astype(np.float32))[:, None].to('cuda')
            spatial.append(torch.einsum('brp,bpd->brd', weight, tokens[:, :-1])[:, 0].cpu().numpy())
    assert before == original.snapshot(model) and all(p.grad is None and not p.requires_grad for p in model.parameters())
    per_slice = np.concatenate(spatial)
    pooled = np.stack([per_slice[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])]).astype(np.float64)
    logits = ((pooled - head['center']) / head['scale']) @ head['weights'].T + head['bias']
    boxes = np.array([row['candidate'] is not None for row in rows])
    assert np.isfinite(logits).all()
    return logits, [boxes[a:b].any() for a, b in zip(offsets[:-1], offsets[1:])], before


def main():
    start = monotonic()
    plan = common.read(HERE / 'protocol.json')
    first = common.read(HERE / 'proposal_receipt.json')
    assert first['development_replay_exact'] and first['two_baselines_exact']
    assert first['input_sha256'][str((HERE / 'protocol.json').relative_to(REPRO.parent))] == digest(HERE / 'protocol.json')
    pack = common.arrays(HERE / 'frozen_proposals.npz', first['output_sha256'])
    base, new, truth = pack['base'], pack['mixed'], pack['labels']
    active = pair_flips(base, new)
    np.testing.assert_array_equal(active, pack['shortlist'])
    assert first['pair_candidates'] == active.sum()
    scores = np.zeros_like(new)
    present = np.zeros(len(new), dtype=bool)
    boxes, seg_meta, state_sha = [], None, None
    if active.any():
        paths, offsets = slices_for(pack['ids'][active])
        np.testing.assert_array_equal(np.diff(offsets), np.diff(pack['offsets'])[active])
        files = files_for(paths)
        boxes, seg_meta = segment(files)
        scores[active], present[active], state_sha = encode(files, boxes, offsets, plan)
        write_json(HERE / 'candidate_region_boxes.json', [dict(path=path, **box) for path, box in zip(paths, boxes)])
    output, veto = region_rule(base, new, scores, present)
    np.testing.assert_array_equal(output[veto], base[veto])
    np.testing.assert_array_equal(output[~veto], new[~veto])
    arms = [('original_EI', pack['original']), ('M1_M2', base), ('M1_M2_RetFiner_region', output)]
    totals, clauses = [], []
    for name, logits in arms:
        values, classes, _ = common.outcomes(ROLE, '110', logits, truth, base)
        totals.append(dict(arm=name, **{k: values[k] for k in ('N','correct',*SEVEN,'PCV_recall','wet_recall',
            'PCV_to_wet','wet_to_PCV')}, corrected_vs_M12=values['repaired_vs_EI'], harmed_vs_M12=values['new_errors_vs_EI']))
        clauses.extend(dict(arm=name, **{k:v for k,v in line.items() if k != 'combination'}) for line in classes)
    baseline_top, proposed = base.argmax(1), new.argmax(1)
    records = [dict(record_id=rid, truth=CLASSES[truth[i]], slice_count=int(pack['offsets'][i+1] - pack['offsets'][i]),
        retfiner_pred=CLASSES[pack['retfiner'][i].argmax()], before_region_pred=CLASSES[proposed[i]],
        pcv_wet_flip=bool(active[i]), candidate_box=bool(present[i]) if active[i] else '', veto=bool(veto[i]),
        region_margin=float(scores[i,proposed[i]]-scores[i,baseline_top[i]]) if active[i] and present[i] else '',
        **{name+'_pred':CLASSES[values[i].argmax()] for name, values in arms},
        **{f'{name}_{label}_logit':float(values[i,j]) for name, values in arms for j, label in enumerate(CLASSES)})
        for i, rid in enumerate(pack['ids'])]
    assert totals[0]['correct'] == 66 and totals[1]['correct'] == 68
    write_csv(HERE / 'metrics.csv', totals)
    write_csv(HERE / 'per_class.csv', clauses)
    write_csv(HERE / 'per_record.csv', records)
    repaired = (baseline_top != truth) & (proposed == truth)
    harmed = (baseline_top == truth) & (proposed != truth)
    write_json(HERE / 'formal_receipt.json', dict(formal_test=True, tests_run=1, model_updates=0,
        physical_patient_independence='UNKNOWN', prior_formal_test_viewed=True, pair_candidates=int(active.sum()),
        pair_candidates_with_box=int(present.sum()), roi_slices=len(boxes), vetoed_repair=int((veto & repaired).sum()),
        vetoed_harm=int((veto & harmed).sum()), vetoed_wrong_to_wrong=int((veto & ~(repaired | harmed)).sum()),
        before_roi_correct=int((proposed == truth).sum()), before_roi_repairs=int(repaired.sum()), before_roi_harms=int(harmed.sum()),
        segmentation_state=seg_meta, mirage_frozen_state=state_sha, seconds=monotonic()-start,
        input_sha256=common.HASHES, metrics_sha256=digest(HERE / 'metrics.csv'), scores_sha256=digest(HERE / 'per_record.csv')))


if __name__ == '__main__':
    main()
