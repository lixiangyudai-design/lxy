"""Frozen slice-wise correction before module 2 on the 79-record development set."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'module3_ped_readout_current_m12_dev79_20261201'
sys.path.insert(0, str(PREVIOUS))
from score_development import CLASSES, MATRIX, ROLE, apply_proposal, common, digest, rebuild_base, record_scores


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_delta(branch, scores):
    original = branch['slice_scores']
    offsets = branch['offsets']
    delta = scores.astype(np.float64) - original
    per_record = np.stack([delta[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])])
    return per_record.astype(branch['mean_oct'].dtype)


def aggregate(branch, scores):
    patched = dict(branch, slice_scores=scores,
                   mean_oct=branch['mean_oct'] + mean_delta(branch, scores))
    # The base helper asserts a native single-slice identity. For a changed singleton
    # its matching reference is the same frozen CFP fusion with the corrected OCT score.
    singleton = branch['counts'] == 1
    reference = branch['single'].copy()
    with torch.inference_mode():
        v = torch.from_numpy
        reference[singleton] = (torch.stack((v(branch['f'][singleton]), v(patched['mean_oct'][singleton])), 1)
                                * v(branch['g'][singleton, :, None])).sum(1).numpy()
    patched['single'] = reference
    return rebuild_base(patched)[0]


def slice_margin(branch, params, layout):
    standardized = lambda x: ((x - params['mean']) / params['scale']) @ params['coefficients'] + params['intercept']
    raw = branch['slice_scores']
    offsets = branch['offsets']
    features = layout.views(dict(maps=branch['maps'], offsets=np.arange(len(raw) + 1)))['permuted_layout']
    delta = standardized(features)
    by_record = np.array([delta[a:b].mean() for a, b in zip(offsets[:-1], offsets[1:])])
    ref = standardized(layout.views(branch)['permuted_layout'])
    np.testing.assert_allclose(by_record, ref, rtol=0, atol=1e-12)
    assert np.isfinite(delta).all()
    return delta, float(np.abs(by_record - ref).max())


def main():
    from evaluate import original as layout

    archive = common.read(HERE.parent / 'ei_current_m12_previous_m3_20261130/receipt.json',
                          'ac9115ea0bb6e3ae211282a0f2d01ab782e9184d9d3159331793523618def5a3')
    for name in ('score_matrix.py', 'median_readout.py', 'protected_writeback.py', 'frozen_writeback.py', 'evaluate.py', 'single_label_metrics.py'):
        relative, sha = next((key, value) for key, value in archive['inputs'].items() if Path(key).name == name)
        common.pin(HERE.parent.parent / relative, sha)
    _, params = common.verify_sources()
    for name in ('fit.py', 'fit_sealed.json'):
        relative, sha = next((key, value) for key, value in archive['inputs'].items() if Path(key).name == name)
        common.pin(HERE.parent.parent / relative, sha)
    pack = common.arrays(MATRIX / 'verified_remote/development79.npz',
                         '7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7')
    archived = read_csv(common.pin(PREVIOUS / 'per_record.csv', 'a44dd384294ec80cd3646b3814f1c242831a5c5f8e8b1c4803218b1bb9da3765'))
    assert len(archived) == len(set(pack['ids'])) == 79 and pack['offsets'][-1] == 134
    assert pack['ids'].tolist() == [row['record_id'] for row in archived]
    y = pack['labels']
    assert [CLASSES[i] for i in y] == [row['truth'] for row in archived]
    branch = common.branch(pack, True)
    base, commit = rebuild_base(branch)
    previous_proposal = common.candidate(branch, base, params)[0]['flip_only']
    old, _, _ = apply_proposal(base, previous_proposal, branch, commit)
    for prefix, scores in [('m12', base), ('old_final', old)]:
        np.testing.assert_array_equal(scores, [[float(row[f'{prefix}_{label}_logit']) for label in CLASSES] for row in archived])

    raw = branch['slice_scores']
    np.testing.assert_array_equal(aggregate(branch, raw), base)
    delta, linear_aggregation_error = slice_margin(branch, params, layout)
    native_eligible = layout.eligible(raw)
    applied, eligible, rejected = layout.apply(raw, delta)
    assert np.array_equal(eligible, native_eligible & ~rejected)
    equal = np.where((eligible & (delta != 0))[:, None], applied, raw).astype(raw.dtype)
    raw_choice = raw.argmax(1)
    native_case_choice = np.repeat(branch['mean_oct'].argmax(1), pack['counts'])
    patch_agrees_with_slice = ((raw_choice == 2) & (delta > 0)) | ((raw_choice == 3) & (delta < 0))
    select = eligible & np.isin(native_case_choice, [2, 3]) & (raw_choice != native_case_choice) & patch_agrees_with_slice
    selective = np.where(select[:, None], equal, raw)
    assert np.array_equal(raw[:, :2], equal[:, :2]) and np.array_equal(raw[:, :2], selective[:, :2])
    np.testing.assert_allclose(np.logaddexp(equal[:, 2].astype(np.float64), equal[:, 3]),
                               np.logaddexp(raw[:, 2].astype(np.float64), raw[:, 3]), rtol=0, atol=1e-6)
    scores_equal, scores_selective = aggregate(branch, equal), aggregate(branch, selective)

    offsets = pack['offsets']
    activity, results = {}, {}
    for arm, patched, scores in [('equal_slice', equal, scores_equal), ('selective_slice', selective, scores_selective)]:
        changed = np.any(patched != raw, axis=1)
        activity[arm] = np.array([changed[a:b].sum() for a, b in zip(offsets[:-1], offsets[1:])])
        np.testing.assert_array_equal(scores[activity[arm] == 0], base[activity[arm] == 0])
        results[arm] = dict(slices_changed=int(changed.sum()), records_with_slice_change=int((activity[arm] > 0).sum()),
                            records_with_logit_change=int(np.any(scores != base, axis=1).sum()),
                            mean_abs_slice_pair_margin_change=float(np.abs((patched[:, 2] - raw[:, 2]) - (patched[:, 3] - raw[:, 3])).mean()))

    arms = [('M1_M2', base), ('old_M3', old), ('equal_slice', scores_equal), ('selective_slice', scores_selective)]
    labels = {name: scores.argmax(1) for name, scores in arms}
    old_p = labels['old_M3']
    base_p = labels['M1_M2']
    metrics, per_class = [], []
    for name, scores in arms:
        m, c = record_scores(name, scores, y, base)
        p = labels[name]
        metrics.append(dict(**m, repairs_vs_old=int(((old_p != y) & (p == y)).sum()),
                            harms_vs_old=int(((old_p == y) & (p != y)).sum()),
                            wrong_to_wrong_vs_M12=int(((base_p != y) & (p != y) & (base_p != p)).sum())))
        per_class.extend(c)
    cases = [dict(record_id=rid, truth=CLASSES[y[i]], oct_count=int(pack['counts'][i]),
                  **{arm + '_changed_slices': int(count[i]) for arm, count in activity.items()},
                  **{arm + '_pred': CLASSES[pred[i]] for arm, pred in labels.items()},
                  **{f'{arm}_{label}_logit': float(scores[i, k]) for arm, scores in arms for k, label in enumerate(CLASSES)})
             for i, rid in enumerate(pack['ids'])]
    slices = []
    for i, rid in enumerate(pack['ids']):
        oct_paths = sorted(rid.split(',')[1].split())
        a, b = offsets[i:i + 2]
        assert len(oct_paths) == b - a
        for k, path in zip(range(a, b), oct_paths):
            slices.append(dict(record_id=rid, oct_path=path, original_slice_class=CLASSES[raw_choice[k]],
                               original_oct_case_class=CLASSES[native_case_choice[k]], patch_delta=float(delta[k]),
                               slice_top_two_eligible=bool(native_eligible[k]), selective=bool(select[k]),
                               **{f'{arm}_{name}_logit': float(arr[k, j]) for arm, arr in [('original', raw), ('equal', equal), ('selective', selective)] for j, name in enumerate(CLASSES)}))
    for name, rows in [('metrics.csv', metrics), ('per_class.csv', per_class), ('per_record.csv', cases), ('per_slice.csv', slices)]:
        save_csv(name, rows)
    receipt = dict(scope=ROLE, baseline_and_old_exact=True, zero_correction_exact=True,
                   affine_head_mean_max_abs_error=linear_aggregation_error, correction_summary=results,
                   fitting=False, formal_test_access=False, image_forward=False, patient_independence='UNKNOWN',
                   source_sha256=common.HASHES, protocol_sha256=digest(HERE / 'protocol.json'), script_sha256=digest(Path(__file__)))
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(dict(metrics=metrics, correction=results, affine_head_mean_max_abs_error=linear_aggregation_error), indent=2))


if __name__ == '__main__':
    main()
