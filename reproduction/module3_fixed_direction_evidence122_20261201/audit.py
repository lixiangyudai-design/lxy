"""Check target-direction evidence from two previously frozen OCT readouts."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
PAIR = (2, 3)
ARMS = ('EI_OCT_linear', 'MIRAGE_OCT_linear')
OLD = 'original_M3_fit255'
INPUTS = {}


def pin(path, expected):
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert digest == expected, path
    INPUTS[str(path.relative_to(ROOT))] = digest
    return path


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with (HERE / path).open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    matched = ROOT / 'module3_paired_upstream_seen_vs_unseen_20261201/per_record.csv'
    origin = read_csv(pin(matched, 'd7699b34d3958d35be60d3a90ecf14c27b5bda7085ea0caffbfd71db16f6c613'))
    stage = ROOT / 'module3_missed_repair_stage122_20261201/existing_slice_support.csv'
    candidates = read_csv(pin(stage, 'c4c8eabb2f4894ad686116a4411829748e822028b3d98ea8d1aab3a0aab28405'))
    target_cases = {r['record_id'] for r in candidates if r['can_confirm_truth'] == 'True' and r['m2_commit'] == 'False'
                    and r[f'{OLD}_first_stage'] == 'opposite_direction'}
    assert len(target_cases) == 2
    scores_file = ROOT / 'module3_mirage_matched_readout_20261130/predictions.npz'
    with np.load(pin(scores_file, 'f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b'), allow_pickle=False) as z:
        arrays = {key.removeprefix('development_ids_'): z[key] for key in z.files if key.startswith('development_ids_')}
    slice_file = ROOT / 'ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz'
    with np.load(pin(slice_file, '166b2303b75263e72f44d95ccc950afde39764994f61f85d8a8f301f62002e34'), allow_pickle=False) as z:
        ids, y, offsets, slice_scores = (z[key] for key in ('ids', 'labels', 'offsets', 'slice_scores'))
    assert len(ids) == len(set(ids)) == len(origin) == 122 and offsets[-1] == len(slice_scores)
    assert ids.tolist() == arrays['ids'].tolist() == [row['record_id'] for row in origin]
    assert np.array_equal(y, arrays['labels']) and [CLASSES[i] for i in y] == [r['truth'] for r in origin]
    base = np.array([[float(r[f'baseline_M12_{c}_logit']) for c in CLASSES] for r in origin])
    old = np.array([[float(r[f'{OLD}_{c}_logit']) for c in CLASSES] for r in origin])
    np.testing.assert_array_equal(base, arrays['historical_module2'])
    np.testing.assert_array_equal(old, arrays['historical_protected_M3'])
    before = base.argmax(1)
    commit = np.array([r['m2_committed'] == 'True' for r in origin])
    eligible = base[:, 2:].min(1) > base[:, :2].max(1)
    alternate = 5 - before
    focus = np.isin(ids, sorted(target_cases))
    details, summary = [], []
    for arm in ARMS:
        logits = arrays[arm]
        assert logits.shape == (122, 4) and np.isfinite(logits).all()
        best = logits.argmax(1)
        unique_best = (logits == logits.max(1, keepdims=True)).sum(1) == 1
        proposal = eligible & unique_best & (best == alternate)
        confirmed = np.zeros(len(y), dtype=bool)
        for i in np.flatnonzero(proposal):
            a, b = offsets[i:i+2]
            confirmed[i] = bool(np.any(slice_scores[a:b,best[i]] > slice_scores[a:b,before[i]]))
        accepted = confirmed & ~commit
        correct = before == y
        target_is_truth = alternate == y
        for mask, part in [(np.ones(len(y), dtype=bool), 'all'), (before == 2, 'pcv_to_wet'), (before == 3, 'wet_to_pcv')]:
            proposed = proposal & mask
            allowed = accepted & mask
            summary.append(dict(arm=arm, part=part, possible_pair_repairs=int((mask & eligible & target_is_truth).sum()),
                                proposals=int(proposed.sum()), proposals_repair=int((proposed & target_is_truth).sum()),
                                proposals_harm=int((proposed & correct).sum()),
                                proposals_wrong_to_wrong=int((proposed & ~correct & ~target_is_truth).sum()),
                                rejected_by_slice=int((proposed & ~confirmed).sum()), blocked_by_m2=int((confirmed & mask & commit).sum()),
                                accepted=int(allowed.sum()), accepted_repair=int((allowed & target_is_truth).sum()),
                                accepted_harm=int((allowed & correct).sum()), accepted_wrong_to_wrong=int((allowed & ~correct & ~target_is_truth).sum()),
                                key_cases_proposed=int((proposed & focus).sum()), key_cases_accepted=int((allowed & focus).sum())))
        for i, rid in enumerate(ids):
            details.append(dict(arm=arm, record_id=str(rid), truth=CLASSES[y[i]], baseline=CLASSES[before[i]],
                                old_M3=CLASSES[old[i].argmax()], four_class_readout=CLASSES[best[i]],
                                readout_pcv_minus_wet=float(logits[i,2]-logits[i,3]), key_case=bool(focus[i]),
                                baseline_eligible=bool(eligible[i]), proposed=bool(proposal[i]), slice_confirmed=bool(confirmed[i]),
                                m2_protected=bool(confirmed[i] and commit[i]), would_accept=bool(accepted[i]),
                                proposal_would_repair=bool(proposal[i] and target_is_truth[i]), proposal_would_harm=bool(proposal[i] and correct[i])))
    write_csv('summary.csv', summary)
    write_csv('per_record.csv', details)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(dict(records=122, roster_and_logits_exact=True, proposal_rule='eligible original top two and alternate is unique frozen four-class winner',
                       target_cases=sorted(target_cases), score_writeback=False, new_fitting=False, model_forward=False,
                       formal_test_access=False, patient_independence='UNKNOWN', source_sha256=INPUTS),f,indent=2)
    print(json.dumps([row for row in summary if row['part'] == 'all'],indent=2))
    print(json.dumps([row for row in details if row['key_case']],indent=2))


if __name__ == '__main__':
    main()
