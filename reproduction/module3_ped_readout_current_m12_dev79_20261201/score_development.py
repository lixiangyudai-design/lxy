"""Compare proposals and fixed writeback on the original 79-record development set."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import softmax

from extract_dev import HERE, REPRO, ROI, VAL_SHA, digest, read_json, roster


MATRIX = REPRO / 'ei_improved_three_module_factorial_20261130'
ORIGINAL = REPRO / 'ei_current_m12_previous_m3_20261130'
sys.path[:0] = [str(MATRIX), str(REPRO / 'module3_new_readout_unused_cohort_20261201')]
import score_matrix as common
from median_readout import CenteredMedianEvidence
from score_proposals import CLASSES, LOGITS, evaluate as compare_proposals


ROLE = 'development79'
SEVEN = ('Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'mAP', 'mAUC', 'mS2')


def record_scores(arm, scores, y, base):
    stats, classes, _ = common.outcomes(ROLE, '110', scores, y, base)
    fields = ('N', 'correct', *SEVEN, 'PCV_to_wet', 'wet_to_PCV')
    row = {key: stats[key] for key in fields}
    row['repaired_vs_M12'] = stats['repaired_vs_EI']
    row['new_errors_vs_M12'] = stats['new_errors_vs_EI']
    return dict(arm=arm, **row), [dict(arm=arm, **{key: val for key, val in r.items() if key != 'combination'}) for r in classes]


def rebuild_base(branch):
    tensor = torch.from_numpy
    offsets = branch['offsets']
    with torch.inference_mode():
        slice_scores = [tensor(branch['slice_scores'][a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
        oct_mean = tensor(branch['mean_oct'])
        median = CenteredMedianEvidence()(oct_mean, slice_scores)
        cfp, route = tensor(branch['f']), tensor(branch['g']).unsqueeze(-1)
        mean = (torch.stack((cfp, oct_mean), dim=1) * route).sum(1).numpy()
        default = (torch.stack((cfp, median), dim=1) * route).sum(1).numpy()
    baseline = np.where((branch['counts'] == 3)[:, None], mean, default)
    assert np.array_equal(baseline[branch['counts'] == 1], branch['single'][branch['counts'] == 1])
    return baseline, baseline.argmax(1) != default.argmax(1)


def apply_proposal(baseline, proposed, branch, commits):
    _, confirmed = common.confirm_oct_flip(baseline, proposed, branch['slice_scores'], branch['offsets'])
    final, applied = common.guarded_writeback(baseline, proposed, confirmed, commits)
    assert np.array_equal(final[~applied], baseline[~applied])
    assert np.array_equal(applied, final.argmax(1) != baseline.argmax(1))
    return final, confirmed, applied


def csv_write(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    freeze = read_json(HERE / 'frozen_export_receipt.json')
    assert not freeze['test_access'] and freeze['model_updates'] == 0
    assert freeze['head_sha256'] == digest(ROI / 'MIRAGE_PED_box_head.npz')
    new = common.arrays(HERE / 'development79_ped_logits.npz', freeze['output_sha256'])
    cache = MATRIX / 'verified_remote/development79.npz'
    lock = read_json(MATRIX / 'verified_remote/completed.json')
    assert lock['dev_module1_exact'] and lock['model_state_unchanged'] and not lock['optimizer_updates']
    pack = common.arrays(cache, lock['exports'][ROLE]['SHA256'])
    ids, offsets, paths = roster()
    assert pack['ids'].tolist() == new['ids'].tolist() == ids
    assert np.array_equal(pack['offsets'], offsets) and np.array_equal(new['offsets'], offsets)
    assert new['paths'].tolist() == paths and np.array_equal(pack['counts'], np.diff(offsets))
    annotation = REPRO.parent / 'datasplit/mmc-amd_val/anno.txt'
    assert digest(annotation) == VAL_SHA
    label_text = [line.rsplit('\t', 1)[1] for line in annotation.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    y = pack['labels']
    assert [CLASSES[i] for i in y] == label_text and tuple(common.CLASS_NAMES) == CLASSES
    prior = read_json(ORIGINAL / 'receipt.json')
    for directory, name in [(common.CHECK, 'frozen_writeback.py'), (common.M3, 'protected_writeback.py'),
                            (common.HOLD, 'evaluate.py'), (MATRIX, 'score_matrix.py'),
                            (REPRO / 'ei_dsmil_patch_interface_20261108', 'median_readout.py'),
                            (REPRO / 'ei_formal_Test_fixed8_20261116', 'single_label_metrics.py')]:
        path = directory / name
        key = str(path.relative_to(REPRO.parent))
        assert prior['inputs'][key] == digest(path)
    branch = common.branch(pack, True)
    baseline, commits = rebuild_base(branch)
    _, parameters = common.verify_sources()
    old_proposal = common.candidate(branch, baseline, parameters)[0]['flip_only']
    old, old_confirmed, old_applied = apply_proposal(baseline, old_proposal, branch, commits)
    before, old_target, old_final = (arr.argmax(1) for arr in (baseline, old_proposal, old))
    replay = dict(rows=len(y), module2_correct=int((before == y).sum()), complete_correct=int((old_final == y).sum()),
                  bypass_commits=int(commits.sum()), proposed=int((old_target != before).sum()),
                  confirmed=int(old_confirmed.sum()), blocked=int((old_confirmed & commits).sum()), applied=int(old_applied.sum()))
    assert all(prior['cohorts'][ROLE][key] == value for key, value in replay.items())
    assert abs(common.outcomes(ROLE, '110', baseline, y, baseline)[0]['mAP'] - 0.9501978558122135) < 1e-12
    assert abs(common.outcomes(ROLE, '111', old, y, baseline)[0]['mAP'] - 0.9434996462969907) < 1e-12

    scores = new['scores']
    roi_top = scores.argmax(1)
    unique = (scores == scores.max(1, keepdims=True)).sum(1) == 1
    use = unique & (((before == 2) & (roi_top == 3)) | ((before == 3) & (roi_top == 2)))
    proposed = baseline.copy()
    proposed[use, 2] = baseline[use, 3]
    proposed[use, 3] = baseline[use, 2]
    assert np.array_equal(proposed.argmax(1) != before, use)
    np.testing.assert_allclose(softmax(baseline.astype(np.float64), axis=1)[:, :2],
                               softmax(proposed.astype(np.float64), axis=1)[:, :2], rtol=0, atol=1e-14)
    ped, ped_confirmed, ped_applied = apply_proposal(baseline, proposed, branch, commits)

    labels = {rid: {'truth': CLASSES[truth]} for rid, truth in zip(ids, y)}
    rows = {rid: dict(baseline=CLASSES[a], old_proposal=CLASSES[b] if a != b else '', old_final=CLASSES[c],
                      **dict(zip(LOGITS, values))) for rid, a, b, c, values in zip(ids, before, old_target, old_final, scores)}
    totals, directions, details = compare_proposals(labels, rows)
    assert totals['new_repair'] + totals['new_harm'] + totals['new_wrong_to_wrong'] == use.sum()
    ped_final = ped.argmax(1)
    for i, detail in enumerate(details):
        detail.update(oct_count=int(pack['counts'][i]), ped_box_available=bool(new['with_box'][i]),
                      m2_commit=bool(commits[i]), old_confirmed=bool(old_confirmed[i]), old_applied=bool(old_applied[i]),
                      ped_confirmed=bool(ped_confirmed[i]), ped_applied=bool(ped_applied[i]),
                      ped_final=CLASSES[ped_final[i]])
        detail.update({f'{arm}_{label}_logit': float(values[i, j])
                       for arm, values in [('m12', baseline), ('old_final', old), ('ped_final', ped)]
                       for j, label in enumerate(CLASSES)})

    for counts, direction in [(totals, None), *((c, d) for d, c in directions.items())]:
        chosen = [i for i, row in enumerate(details) if direction is None or row['direction'] == direction]
        counts.update(ped_confirmed=sum(bool(ped_confirmed[i]) for i in chosen),
                      ped_blocked_by_m2=sum(bool(ped_confirmed[i] and commits[i]) for i in chosen),
                      ped_applied=sum(bool(ped_applied[i]) for i in chosen),
                      ped_applied_repairs=sum(bool(ped_applied[i] and ped_final[i] == y[i]) for i in chosen),
                      ped_applied_harms=sum(bool(ped_applied[i] and before[i] == y[i]) for i in chosen),
                      ped_applied_wrong_to_wrong=sum(bool(ped_applied[i] and before[i] != y[i] and ped_final[i] != y[i]) for i in chosen),
                      ped_applied_repairs_old_never_proposed=sum(ped_applied[i] and details[i]['new_hits_old_miss'] for i in chosen),
                      ped_applied_new_harms_vs_old_proposals=sum(ped_applied[i] and details[i]['newly_proposed_harm'] for i in chosen),
                      ped_applied_harms_vs_old_final=sum(ped_applied[i] and details[i]['new_harm_to_old_correct'] for i in chosen))
    metrics, per_class = [], []
    for arm, values in [('M1_M2', baseline), ('M1_M2_old_M3', old), ('M1_M2_PED_diagnostic', ped)]:
        metric, classes = record_scores(arm, values, y, baseline)
        metrics.append(metric)
        per_class.extend(classes)
    base_metrics, _, new_metrics = metrics
    checks = dict(newly_repaired_through_gate=bool(totals['ped_applied_repairs_old_never_proposed']),
                  positive_net=new_metrics['correct'] > base_metrics['correct'],
                  macro_f1_held=new_metrics['Macro_F1'] >= base_metrics['Macro_F1'],
                  mAP_held=new_metrics['mAP'] >= base_metrics['mAP'])
    csv_write('metrics.csv', metrics)
    csv_write('per_class.csv', per_class)
    csv_write('per_record.csv', details)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(scope=ROLE, status='COMPLETE_EXPLORATORY', passed=all(checks.values()), criteria=checks,
                       old_replay=replay, counts=totals, by_direction=directions,
                       records_with_any_box=int(new['with_box'].sum()), test_access=False,
                       patient_independence='UNKNOWN', weights_updated=0, inputs=common.HASHES,
                       code_and_protocol_sha256={p.name: digest(p) for p in [Path(__file__), HERE / 'protocol.json', HERE / 'extract_dev.py']}),
                  handle, indent=2, default=int)
    print(json.dumps(dict(criteria=checks, counts=totals, by_direction=directions, metrics=metrics), default=int, indent=2))


if __name__ == '__main__':
    main()
