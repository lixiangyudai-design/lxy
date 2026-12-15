"""Apply the locked selective slice correction to MMC-AMD formal Test79."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
DEV = REPRO / 'module3_slicewise_before_m2_dev79_20261201'
ARCHIVE = REPRO / 'ei_current_m12_previous_m3_20261130'
sys.path.insert(0, str(DEV))
from replay import (CLASSES, MATRIX, PREVIOUS, aggregate, apply_proposal, common, digest,
                    read_csv, rebuild_base, slice_margin)


ROLE = 'formal_test79'
BASE = 'current_M1_M2'
OLD = 'current_M1_M2_previous_M3'
NEW = 'selective_slicewise_before_M2'
SEVEN = ('Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'mAP', 'mAUC', 'mS2')


def write_csv(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selective_correction(branch, params, layout):
    # Mirror the sealed development block, then check exact scores and flags on development79.
    raw = branch['slice_scores']
    delta, affine_error = slice_margin(branch, params, layout)
    native_eligible = layout.eligible(raw)
    applied, eligible, rejected = layout.apply(raw, delta)
    assert np.array_equal(eligible, native_eligible & ~rejected)
    equal = np.where((eligible & (delta != 0))[:, None], applied, raw).astype(raw.dtype)
    raw_choice = raw.argmax(1)
    native_case_choice = np.repeat(branch['mean_oct'].argmax(1), branch['counts'])
    patch_agrees_with_slice = ((raw_choice == 2) & (delta > 0)) | ((raw_choice == 3) & (delta < 0))
    select = eligible & np.isin(native_case_choice, [2, 3]) & (raw_choice != native_case_choice) & patch_agrees_with_slice
    selective = np.where(select[:, None], equal, raw)
    assert np.array_equal(raw[:, :2], selective[:, :2])
    np.testing.assert_allclose(np.logaddexp(selective[:, 2].astype(np.float64), selective[:, 3]),
                               np.logaddexp(raw[:, 2].astype(np.float64), raw[:, 3]), rtol=0, atol=1e-6)
    return selective, select, delta, affine_error


def match_logits(scores, rows, name):
    np.testing.assert_array_equal(scores, [[float(row[f'{name}_{label}_logit']) for label in CLASSES] for row in rows])


def verify_development(params, layout):
    pack = common.arrays(MATRIX / 'verified_remote/development79.npz', '7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7')
    rows = read_csv(common.pin(DEV / 'per_record.csv', '3e3bd3a969482682d91fc92bb3d4bb6813ddeb78bdaa60e1a58e62032d8ef8fb'))
    slices = read_csv(common.pin(DEV / 'per_slice.csv', '69b48402e9954e928756031a7764643bb20d9d0f40ec20b32f0ece7b2ef2dfe2'))
    assert len(rows) == 79 and pack['ids'].tolist() == [r['record_id'] for r in rows]
    assert [CLASSES[i] for i in pack['labels']] == [r['truth'] for r in rows]
    branch = common.branch(pack, True)
    corrected, flags, _, _ = selective_correction(branch, params, layout)
    slice_ids = [rid for rid in pack['ids'] for _ in sorted(rid.split(',')[1].split())]
    slice_paths = [path for rid in pack['ids'] for path in sorted(rid.split(',')[1].split())]
    assert list(zip(slice_ids, slice_paths)) == [(r['record_id'], r['oct_path']) for r in slices]
    np.testing.assert_array_equal(flags, [r['selective'] == 'True' for r in slices])
    match_logits(corrected, slices, 'selective')
    match_logits(aggregate(branch, corrected), rows, 'selective_slice')
    assert int(flags.sum()) == 7


def differences(before, after, truth):
    return dict(gains=int(((before != truth) & (after == truth)).sum()),
                harms=int(((before == truth) & (after != truth)).sum()),
                wrong_to_wrong=int(((before != truth) & (after != truth) & (before != after)).sum()))


def main():
    from evaluate import original as layout

    development = common.read(DEV / 'receipt.json', '1666628c3647cba5508d40449ecd9769f5d60dadb9d2af54b540c7a5949c6084')
    common.pin(DEV / 'protocol.json', development['protocol_sha256'])
    common.pin(DEV / 'replay.py', development['script_sha256'])
    score_meta = common.read(PREVIOUS / 'receipt.json', '98e5d5bb1c708c66aa76398f2154e5e55f754a92411a10250be4bd0beb0d3483')
    common.pin(PREVIOUS / 'score_development.py', score_meta['code_and_protocol_sha256']['score_development.py'])
    for source, sha in development['source_sha256'].items():
        common.pin(REPRO.parent / source, sha)
    _, params = common.verify_sources()
    verify_development(params, layout)

    anchors = common.read(MATRIX / 'verified_remote/completed.json', '2031395032dfd7f785ccc36c45649bd058227af38ba9c0e6427fff0503cf6fc3')
    assert anchors['model_state_unchanged'] and not anchors['optimizer_updates']
    pack = common.arrays(MATRIX / 'verified_remote/formal_test79.npz', anchors['exports'][ROLE]['SHA256'])
    annotation = common.pin(REPRO.parent / 'datasplit/mmc-amd_test/anno.txt', '9722ec89840b94b1cbe7ba3ef9d53d24b73d4c6e22b53cee5fe49f0f7e9e62ae')
    expected = [tuple(line.rsplit(maxsplit=1)) for line in annotation.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    y = pack['labels']
    assert len(expected) == len(set(pack['ids'])) == 79
    assert expected == list(zip(pack['ids'], [CLASSES[i] for i in y]))
    offsets = pack['offsets']
    assert np.array_equal(np.diff(offsets), pack['counts']) and offsets[-1] == 131
    historical_rows = [r for r in read_csv(common.pin(ARCHIVE / 'per_record.csv', '2247ea6ac7dfc4f84eaf84e9076c220dbe7c302d7a9e27ab383c5b218b036047')) if r['split'] == ROLE]
    assert [r['record_id'] for r in historical_rows] == pack['ids'].tolist()
    assert [r['truth'] for r in historical_rows] == [CLASSES[i] for i in y]
    historical_metrics = read_csv(common.pin(ARCHIVE / 'overall_metrics.csv', '4d1964eb58e0ec925b88bd8a95419390857e3cf96938820bef60ff04656b3f48'))

    ei = pack['plain_single']
    branch = common.branch(pack, True)
    base, commit = rebuild_base(branch)
    proposal = common.candidate(branch, base, params)[0]['flip_only']
    old, confirmed, old_applied = apply_proposal(base, proposal, branch, commit)
    for name, scores in [('original_EI', ei), (BASE, base), (OLD, old)]:
        match_logits(scores, historical_rows, name)
    for name, flags in [('m2_bypass_commit', commit), ('m3_confirmed', confirmed), ('m3_applied', old_applied)]:
        np.testing.assert_array_equal(flags, [row[name] == 'True' for row in historical_rows])
    raw = branch['slice_scores']
    np.testing.assert_array_equal(aggregate(branch, raw), base)
    corrected, selected, delta, affine_error = selective_correction(branch, params, layout)
    new = aggregate(branch, corrected)
    changed = np.any(corrected != raw, axis=1)
    changed_count = np.array([changed[a:b].sum() for a, b in zip(offsets[:-1], offsets[1:])])
    np.testing.assert_array_equal(new[changed_count == 0], base[changed_count == 0])

    arms = [('original_EI', ei), (BASE, base), (OLD, old), (NEW, new)]
    predictions = {name: array.argmax(1) for name, array in arms}
    metrics, per_class = [], []
    for name, array in arms:
        summary, classes, _ = common.outcomes(ROLE, '110', array, y, base)
        if name != NEW:
            archived = next(row for row in historical_metrics if row['split'] == ROLE and row['variant'] == name)
            assert all(float(archived[k]) == summary[k] for k in ('correct', *SEVEN))
        metrics.append(dict(variant=name, **{k: summary[k] for k in ('N', 'correct', *SEVEN, 'PCV_to_wet', 'wet_to_PCV')},
                            **{f'{key}_vs_{name}': value for name in ('original_EI', BASE, OLD)
                               for key, value in differences(predictions[name], array.argmax(1), y).items()}))
        per_class.extend(dict(variant=name, **{k: v for k, v in r.items() if k != 'combination'}) for r in classes)

    records, slices = [], []
    for i, rid in enumerate(pack['ids']):
        records.append(dict(record_id=rid, truth=CLASSES[y[i]], oct_count=int(pack['counts'][i]), changed_slices=int(changed_count[i]),
                            **{name+'_pred': CLASSES[values[i]] for name, values in predictions.items()},
                            **{f'{name}_{label}_logit': float(array[i,j]) for name, array in arms for j, label in enumerate(CLASSES)}))
        a, b = offsets[i:i+2]
        paths = sorted(rid.split(',')[1].split())
        assert len(paths) == b-a
        for k, path in zip(range(a,b), paths):
            slices.append(dict(record_id=rid, path=path, selected=bool(selected[k]), changed=bool(changed[k]), patch_delta=float(delta[k]),
                               **{f'{name}_{label}_logit': float(array[k,j]) for name, array in [('original', raw), ('corrected', corrected)] for j, label in enumerate(CLASSES)}))

    counts = dict(selected_slices=int(selected.sum()), changed_slices=int(changed.sum()), changed_records=int((changed_count>0).sum()),
                  changed_logit_rows=int(np.any(new != base, axis=1).sum()), changed_class_rows=int((new.argmax(1) != base.argmax(1)).sum()))
    for name, rows in [('metrics.csv', metrics), ('per_class.csv', per_class), ('per_record.csv', records), ('per_slice.csv', slices)]:
        write_csv(name, rows)
    result = dict(scope=ROLE, dev_bitwise_replay=True, historical_reference_logits_exact=True, zero_correction_exact=True,
                  affine_head_mean_max_abs_error=affine_error, counts=counts, training=False, image_forward=False,
                  test_tuning=False, patient_independence='UNKNOWN', source_sha256=common.HASHES,
                  protocol_sha256=digest(HERE / 'protocol.json'), script_sha256=digest(Path(__file__)))
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(counts=counts, metrics=metrics), indent=2))


if __name__ == '__main__':
    main()
