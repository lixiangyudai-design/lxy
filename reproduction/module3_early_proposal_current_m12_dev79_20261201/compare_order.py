"""Replay the old Patch candidate before versus after OCT aggregation on development79."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'module3_ped_readout_current_m12_dev79_20261201'
sys.path.insert(0, str(PREVIOUS))
from score_development import (
    CLASSES, MATRIX, ROLE, apply_proposal, common, digest, read_json, rebuild_base, record_scores,
)


def write_csv(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def transfer_to_m2(m1, m2, early):
    """Keep the early class preference within the late baseline's two-class probability mass."""
    m1_label, m2_label, target = (value.argmax(1) for value in (m1, m2, early))
    proposed = m1_label != target
    already_target = proposed & (target == m2_label)
    eligible = m2[:, 2:].min(1) > m2[:, :2].max(1)
    applicable = proposed & ~already_target & eligible
    adjusted = m2.astype(np.float64, copy=True)
    late, candidate = adjusted[applicable, 2:], early[applicable, 2:]
    correction = np.logaddexp(late[:, 0], late[:, 1]) - np.logaddexp(candidate[:, 0], candidate[:, 1])
    adjusted[applicable, 2:] = candidate + correction[:, None]
    unchanged_input = applicable & np.all(m1 == m2, axis=1)
    adjusted[unchanged_input] = early[unchanged_input]
    outside_wins = applicable & (adjusted.argmax(1) != target)
    adjusted[outside_wins] = m2[outside_wins]
    sent = applicable & ~outside_wins
    assert np.array_equal(adjusted.argmax(1) != m2_label, sent)
    assert np.array_equal(adjusted[~sent], m2[~sent])
    assert np.array_equal(adjusted[:, :2], m2[:, :2])
    base_pair = m2.astype(np.float64)[:, 2:]
    np.testing.assert_allclose(np.logaddexp(base_pair[:, 0], base_pair[:, 1]),
                               np.logaddexp(adjusted[:, 2], adjusted[:, 3]), atol=1e-12, rtol=0)
    return adjusted, proposed, already_target, eligible, outside_wins, sent


def as_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    previous_rows_path = common.pin(PREVIOUS / 'per_record.csv', 'a44dd384294ec80cd3646b3814f1c242831a5c5f8e8b1c4803218b1bb9da3765')
    previous_rows = as_rows(previous_rows_path)
    cache_digest = '7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7'
    pack = common.arrays(MATRIX / 'verified_remote/development79.npz', cache_digest)
    assert len(previous_rows) == len(pack['ids']) == 79 and len(set(pack['ids'])) == 79
    assert pack['ids'].tolist() == [row['record_id'] for row in previous_rows]
    y = pack['labels']
    assert [CLASSES[i] for i in y] == [row['truth'] for row in previous_rows]

    branch = common.branch(pack, True)
    first = branch['single']
    base, commits = rebuild_base(branch)
    ancestors, params = common.verify_sources()
    for key, name in [('fit_sealed_sha256', 'fit_sealed.json'), ('feature_code_sha256', 'fit.py')]:
        common.pin(HERE.parent / 'ei_m3_spatial_evidence_matched_20261123' / name, ancestors[key])
    prior = read_json(HERE.parent / 'ei_current_m12_previous_m3_20261130/receipt.json')
    for parent, name in [(common.CHECK, 'frozen_writeback.py'), (common.M3, 'protected_writeback.py'), (common.HOLD, 'evaluate.py')]:
        path = parent / name
        common.pin(path, prior['inputs'][str(path.relative_to(HERE.parent.parent))])
    late_proposal = common.candidate(branch, base, params)[0]['flip_only']
    late, late_confirmed, late_applied = apply_proposal(base, late_proposal, branch, commits)
    for key, value in [('m12', base), ('old_final', late)]:
        np.testing.assert_array_equal(value, [[float(row[f'{key}_{label}_logit']) for label in CLASSES] for row in previous_rows])
    for key, value in [('old_applied', late_applied), ('old_confirmed', late_confirmed), ('m2_commit', commits)]:
        np.testing.assert_array_equal(value, [row[key] == 'True' for row in previous_rows])

    early_raw = common.candidate(branch, first, params)[0]['flip_only']
    rebased, first_proposed, m2_already_target, eligible, outside, sent = transfer_to_m2(first, base, early_raw)
    early, early_confirmed, early_applied = apply_proposal(base, rebased, branch, commits)
    first_label, base_label, late_cand, late_label, early_cand, early_label = (
        array.argmax(1) for array in (first, base, late_proposal, late, early_raw, early))
    late_proposed = late_cand != base_label
    details = []
    for i, rid in enumerate(pack['ids']):
        details.append(dict(record_id=rid, truth=CLASSES[y[i]], oct_count=int(pack['counts'][i]),
                            m1=CLASSES[first_label[i]], m12=CLASSES[base_label[i]],
                            late_candidate=CLASSES[late_cand[i]] if late_proposed[i] else '',
                            early_candidate=CLASSES[early_cand[i]] if first_proposed[i] else '',
                            early_target_already_m2=bool(m2_already_target[i]), m12_top_two_eligible=bool(eligible[i]),
                            early_pair_transfer_blocked=bool(outside[i]),
                            early_sent=bool(sent[i]), late_confirmed=bool(late_confirmed[i]), early_confirmed=bool(early_confirmed[i]),
                            m2_commit=bool(commits[i]), late_applied=bool(late_applied[i]), early_applied=bool(early_applied[i]),
                            late_final=CLASSES[late_label[i]], early_final=CLASSES[early_label[i]],
                            **{f'{arm}_{label}_logit': float(values[i, j]) for arm, values in
                               [('m12', base), ('late_final', late), ('early_final', early)] for j, label in enumerate(CLASSES)}))
    metrics, classes = [], []
    for name, scores in [('M1_M2', base), ('M3_late_proposal', late), ('M3_early_proposal', early)]:
        row, per_class = record_scores(name, scores, y, base)
        metrics.append(row)
        classes.extend(per_class)

    directional = []
    for source, target in [(2, 3), (3, 2)]:
        for label, mask, proposals, applied, final in [
            ('late', late_proposed, late_cand, late_applied, late_label),
            ('early', sent, early_cand, early_applied, early_label),
        ]:
            d = (base_label == source) & (proposals == target)
            directional.append(dict(arm=label, from_class=CLASSES[source], target=CLASSES[target],
                                    opportunity=int(((base_label == source) & (y == target)).sum()),
                                    proposed=int((d & mask).sum()), proposed_repair=int((d & mask & (y == target)).sum()),
                                    proposed_harm=int((d & mask & (y == source)).sum()),
                                    actual_repair=int((d & applied & (final == y)).sum()),
                                    actual_harm=int((d & applied & (y == source)).sum())))
    added_correct = (late_label != y) & (early_label == y)
    added_error = (late_label == y) & (early_label != y)
    missed = (base_label != y) & ~late_proposed
    counts = dict(early_first_proposed=int(first_proposed.sum()), early_already_target_at_module2=int(m2_already_target.sum()),
                  early_blocked_by_m2_top_two=int((first_proposed & ~m2_already_target & ~eligible).sum()),
                  early_rebase_would_leave_pair=int(outside.sum()), early_sent=int(sent.sum()),
                  late_proposed=int(late_proposed.sum()), early_confirmed=int(early_confirmed.sum()),
                  early_blocked_by_m2_commit=int((early_confirmed & commits).sum()), early_applied=int(early_applied.sum()),
                  early_proposed_repairs_previously_missed=int((sent & missed & (early_cand == y)).sum()),
                  early_applied_repairs_previously_missed=int((early_applied & missed & (early_label == y)).sum()),
                  early_repairs_vs_late=int(added_correct.sum()), early_harms_vs_late=int(added_error.sum()),
                  final_label_changes_vs_late=int((late_label != early_label).sum()),
                  final_logits_rows_differ_vs_late=int(np.any(late != early, axis=1).sum()))
    checks = dict(repairs_old_missed=counts['early_applied_repairs_previously_missed'] > 0,
                  improves_correct_vs_late=metrics[2]['correct'] > metrics[1]['correct'],
                  no_harm_vs_late=not added_error.any(),
                  preserves_macro_f1_vs_m12=metrics[2]['Macro_F1'] >= metrics[0]['Macro_F1'],
                  preserves_mAP_vs_m12=metrics[2]['mAP'] >= metrics[0]['mAP'])
    write_csv('metrics.csv', metrics)
    write_csv('per_class.csv', classes)
    write_csv('per_record.csv', details)
    write_csv('directional.csv', directional)
    receipt = dict(scope='development79', criteria=checks, passed=all(checks.values()), counts=counts,
                   base_and_late_outputs_exact=True, source_sha256=common.HASHES,
                   protocol_sha256=digest(HERE / 'protocol.json'), script_sha256=digest(Path(__file__)),
                   formal_test_access=False, training=False, image_forward=False)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print(json.dumps(dict(counts=counts, checks=checks, metrics=metrics, directional=directional), indent=2))


if __name__ == '__main__':
    main()
