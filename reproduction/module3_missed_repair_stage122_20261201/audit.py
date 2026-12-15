"""Locate the first blocking stage for each baseline error in the matched 122-record replay."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'module3_paired_upstream_seen_vs_unseen_20261201'
CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
PAIR = ('pcv', 'wet_amd')
ARMS = ('original_M3_fit255', 'seen_fit61', 'unseen_fit61')
STAGES = ('outside_target_pair', 'top_two_entry', 'opposite_direction', 'zero_residual',
          'right_direction_not_enough', 'outside_class_guard', 'slice_did_not_confirm',
          'protected_by_M2', 'repaired')


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    with (HERE / name).open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_proposal(logits, residual):
    """Independent audit of the sealed fixed-strength two-class arithmetic."""
    base = CLASSES[np.argmax(logits)]
    eligible = bool(min(logits[2:]) > max(logits[:2]))
    pair_margin = float(logits[2] - logits[3]) + residual
    if not eligible:
        return '', eligible, False, pair_margin
    pair_mass = np.logaddexp(logits[2], logits[3])
    candidate = logits.copy()
    candidate[2] = pair_mass - np.logaddexp(0, -pair_margin)
    candidate[3] = pair_mass - np.logaddexp(0, pair_margin)
    outside = bool(max(candidate[2:]) <= max(candidate[:2]))
    after = CLASSES[np.argmax(candidate)]
    return '' if outside or after == base else after, eligible, outside, pair_margin


def explain(row, arm):
    truth, base = row['truth'], row['baseline_pred']
    logits = np.array([float(row[f'baseline_M12_{name}_logit']) for name in CLASSES])
    assert np.isfinite(logits).all() and CLASSES[logits.argmax()] == base
    residual = float(row[f'{arm}_residual'])
    assert np.isfinite(residual)
    candidate, eligible, outside, pair_after = replay_proposal(logits, residual)
    assert candidate == row[f'{arm}_candidate']
    confirm = row[f'{arm}_confirmed'] == 'True'
    commit = row['m2_committed'] == 'True'
    applied = row[f'{arm}_applied'] == 'True'
    assert not confirm or candidate
    assert applied == (confirm and not commit)
    assert row[f'{arm}_pred'] == (candidate if applied else base)

    within_pair = base in PAIR and truth in PAIR and truth != base
    target_sign = (1 if truth == 'pcv' else -1) if within_pair else None
    toward_truth = residual * target_sign if within_pair else None
    margin_before = float(logits[2]-logits[3]) * target_sign if within_pair else None
    margin_after = pair_after * target_sign if within_pair else None
    if not within_pair:
        stage = 'outside_target_pair'
    elif not eligible:
        stage = 'top_two_entry'
    elif toward_truth < 0:
        stage = 'opposite_direction'
    elif toward_truth == 0:
        stage = 'zero_residual'
    elif margin_after < 0 or (margin_after == 0 and truth == 'wet_amd'):
        stage = 'right_direction_not_enough'
    elif outside:
        stage = 'outside_class_guard'
    elif not confirm:
        assert candidate == truth
        stage = 'slice_did_not_confirm'
    elif commit:
        assert candidate == truth
        stage = 'protected_by_M2'
    else:
        assert applied and candidate == truth
        stage = 'repaired'
    return dict(arm=arm, record_id=row['record_id'], baseline=base, truth=truth,
                direction=f'{base}->{truth}' if within_pair else 'outside_target_pair',
                first_stage=stage, native_pcv_minus_wet_residual=residual,
                truth_margin_before=margin_before, residual_toward_truth=toward_truth,
                hypothetical_truth_margin_after_residual=margin_after,
                top_two_eligible=eligible, proposal=candidate, confirmed=confirm,
                m2_protected=bool(commit and confirm), final=row[f'{arm}_pred'])


def main():
    audited = SOURCE / 'per_record.csv'
    expected = 'd7699b34d3958d35be60d3a90ecf14c27b5bda7085ea0caffbfd71db16f6c613'
    assert sha(audited) == expected
    archived = read_csv(audited)
    assert len(archived) == len({r['record_id'] for r in archived}) == 122
    errors = [row for row in archived if row['truth'] != row['baseline_pred']]
    assert len(errors) == 20
    audit = [explain(row, arm) for arm in ARMS for row in errors]
    table, totals = [], []
    for arm in ARMS:
        rows = [r for r in audit if r['arm'] == arm]
        for direction in ('pcv->wet_amd', 'wet_amd->pcv', 'outside_target_pair'):
            cases = [r for r in rows if r['direction'] == direction]
            counts = Counter(r['first_stage'] for r in cases)
            table.append(dict(arm=arm, direction=direction, n=len(cases), **{s:counts[s] for s in STAGES}))
        in_pair = [r for r in rows if r['direction'] != 'outside_target_pair']
        entered = [r for r in in_pair if r['top_two_eligible']]
        first = Counter(r['first_stage'] for r in rows)
        assert len(in_pair) == 16
        totals.append(dict(arm=arm, all_errors=len(rows), within_pair=len(in_pair), passed_top_two=len(entered),
                           direction_toward_truth_among_entered=sum(r['residual_toward_truth'] > 0 for r in entered),
                           **{stage:first[stage] for stage in STAGES}))
    original, seen, unseen = totals
    assert (original['repaired'], seen['repaired'], unseen['repaired']) == (2, 2, 1)
    for name, rows in [('per_error.csv', audit), ('stage_by_direction.csv', table), ('stage_total.csv', totals)]:
        save_csv(name, rows)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(dict(input_SHA256=expected, saved_proposal_and_final_labels_replayed_exactly=True, records=122, baseline_errors=20,
                       arm_error_rows=len(audit), formal_test_access=False, fit=False, image_forward=False,
                       patient_independence='UNKNOWN', output_SHA256={name:sha(HERE/name) for name in ('per_error.csv','stage_by_direction.csv','stage_total.csv')}), f, indent=2)
    print(json.dumps(dict(totals=totals, by_direction=table), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
