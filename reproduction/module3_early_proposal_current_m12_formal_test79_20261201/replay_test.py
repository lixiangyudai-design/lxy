"""Apply the locked development rule once to the archived formal Test predictions."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
DEV = REPRO / 'module3_early_proposal_current_m12_dev79_20261201'
ARCHIVE = REPRO / 'ei_current_m12_previous_m3_20261130'
sys.path.insert(0, str(DEV))
from compare_order import CLASSES, MATRIX, apply_proposal, as_rows, common, rebuild_base, transfer_to_m2

ROLE = 'formal_test79'
BASE = 'current_M1_M2'
OLD = 'current_M1_M2_previous_M3'
NEW = 'current_M1_M2_early_M3'
METRICS = ('Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'mAP', 'mAUC', 'mS2')


def save_csv(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    dev = common.read(DEV / 'receipt.json', '08e5f604b3e057e39a6c30c1c3253c78bffbea03635543ba713210c012f8ca65')
    common.pin(DEV / 'protocol.json', dev['protocol_sha256'])
    common.pin(DEV / 'compare_order.py', dev['script_sha256'])
    archival = common.read(ARCHIVE / 'receipt.json', 'ac9115ea0bb6e3ae211282a0f2d01ab782e9184d9d3159331793523618def5a3')
    for name in ('score_matrix.py', 'median_readout.py', 'protected_writeback.py', 'frozen_writeback.py', 'evaluate.py', 'single_label_metrics.py'):
        key, sha = next((k, v) for k, v in archival['inputs'].items() if Path(k).name == name)
        common.pin(REPRO.parent / key, sha)
    anchors = common.read(MATRIX / 'verified_remote/completed.json', '2031395032dfd7f785ccc36c45649bd058227af38ba9c0e6427fff0503cf6fc3')
    assert anchors['model_state_unchanged'] and anchors['optimizer_updates'] == 0
    test_cache = MATRIX / 'verified_remote/formal_test79.npz'
    pack = common.arrays(test_cache, anchors['exports'][ROLE]['SHA256'])
    annotation = common.pin(REPRO.parent / 'datasplit/mmc-amd_test/anno.txt',
                            '9722ec89840b94b1cbe7ba3ef9d53d24b73d4c6e22b53cee5fe49f0f7e9e62ae')
    roles = [tuple(line.rsplit(maxsplit=1)) for line in annotation.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    y = pack['labels']
    assert len(roles) == len(set(pack['ids'])) == 79
    assert roles == list(zip(pack['ids'], [CLASSES[i] for i in y]))
    assert np.array_equal(np.diff(pack['offsets']), pack['counts']) and pack['offsets'][-1] == 131
    old_rows = [row for row in as_rows(common.pin(ARCHIVE / 'per_record.csv', '2247ea6ac7dfc4f84eaf84e9076c220dbe7c302d7a9e27ab383c5b218b036047')) if row['split'] == ROLE]
    assert [r['record_id'] for r in old_rows] == pack['ids'].tolist()
    assert [r['truth'] for r in old_rows] == [CLASSES[i] for i in y]
    old_metrics = as_rows(common.pin(ARCHIVE / 'overall_metrics.csv', '4d1964eb58e0ec925b88bd8a95419390857e3cf96938820bef60ff04656b3f48'))

    branch = common.branch(pack, True)
    m1 = branch['single']
    m2, commits = rebuild_base(branch)
    ancestors, params = common.verify_sources()
    for key, name in [('fit_sealed_sha256', 'fit_sealed.json'), ('feature_code_sha256', 'fit.py')]:
        common.pin(REPRO / 'ei_m3_spatial_evidence_matched_20261123' / name, ancestors[key])
    late_proposal = common.candidate(branch, m2, params)[0]['flip_only']
    late, late_confirmed, late_applied = apply_proposal(m2, late_proposal, branch, commits)
    for prefix, arr in [('current_M1', m1), (BASE, m2), (OLD, late)]:
        np.testing.assert_array_equal(arr, [[float(r[f'{prefix}_{name}_logit']) for name in CLASSES] for r in old_rows])
    for key, flag in [('m2_bypass_commit', commits), ('m3_proposed', late_proposal.argmax(1) != m2.argmax(1)),
                      ('m3_confirmed', late_confirmed), ('m3_applied', late_applied)]:
        np.testing.assert_array_equal(flag, [r[key] == 'True' for r in old_rows])

    early_raw = common.candidate(branch, m1, params)[0]['flip_only']
    transferred, raw_proposed, already, eligible, outside, sent = transfer_to_m2(m1, m2, early_raw)
    early, early_confirmed, early_applied = apply_proposal(m2, transferred, branch, commits)
    inputs = [(BASE, m2), (OLD, late), (NEW, early)]
    base_p, late_p, early_p, late_candidate, early_candidate = (s.argmax(1) for s in (m2, late, early, late_proposal, early_raw))
    metrics, per_class = [], []
    for variant, scores in inputs:
        summary, classes, _ = common.outcomes(ROLE, '110', scores, y, m2)
        if variant != NEW:
            row = next(r for r in old_metrics if r['split'] == ROLE and r['variant'] == variant)
            assert all(float(row[key]) == summary[key] for key in ('correct', *METRICS))
        predicted = scores.argmax(1)
        metrics.append(dict(variant=variant, **{key: summary[key] for key in ('N', 'correct', *METRICS, 'PCV_to_wet', 'wet_to_PCV')},
                            repairs_vs_m12=int(((base_p != y) & (predicted == y)).sum()),
                            harms_vs_m12=int(((base_p == y) & (predicted != y)).sum()),
                            repairs_vs_old=int(((late_p != y) & (predicted == y)).sum()),
                            harms_vs_old=int(((late_p == y) & (predicted != y)).sum())))
        per_class.extend(dict(variant=variant, **{key: value for key, value in r.items() if key != 'combination'}) for r in classes)
    per_record = []
    for i, rid in enumerate(pack['ids']):
        per_record.append(dict(record_id=rid, truth=CLASSES[y[i]], oct_count=int(pack['counts'][i]),
                               m1=CLASSES[m1[i].argmax()], m12=CLASSES[base_p[i]],
                               late_candidate=CLASSES[late_candidate[i]] if late_candidate[i] != base_p[i] else '',
                               early_candidate=CLASSES[early_candidate[i]] if raw_proposed[i] else '',
                               early_target_already_m2=bool(already[i]), early_sent=bool(sent[i]),
                               m2_commit=bool(commits[i]), old_confirmed=bool(late_confirmed[i]),
                               early_confirmed=bool(early_confirmed[i]), late_applied=bool(late_applied[i]),
                               early_applied=bool(early_applied[i]), late_final=CLASSES[late_p[i]], early_final=CLASSES[early_p[i]],
                               **{f'{key}_{cls}_logit': float(arr[i, j]) for key, arr in inputs for j, cls in enumerate(CLASSES)}))
    directions = []
    for source, target in [(2, 3), (3, 2)]:
        for arm, proposal, target_p, applied, final in [('late', late_candidate != base_p, late_candidate, late_applied, late_p),
                                                       ('early', sent, early_candidate, early_applied, early_p)]:
            direction = (base_p == source) & (target_p == target)
            directions.append(dict(arm=arm, before=CLASSES[source], target=CLASSES[target],
                                   repair_opportunities=int(((base_p == source) & (y == target)).sum()),
                                   proposals=int((direction & proposal).sum()),
                                   actual_repairs=int((direction & applied & (final == y)).sum()),
                                   actual_harms=int((direction & applied & (base_p == y)).sum())))
    counts = dict(early_proposed=int(raw_proposed.sum()), early_targets_already_m2=int(already.sum()),
                  early_blocked_by_top_two=int((raw_proposed & ~already & ~eligible).sum()), early_exits_pair=int(outside.sum()),
                  early_sent=int(sent.sum()), early_confirmed=int(early_confirmed.sum()),
                  early_blocked_by_m2_commit=int((early_confirmed & commits).sum()), early_applied=int(early_applied.sum()),
                  early_only_correct_vs_late=int(((early_p == y) & (late_p != y)).sum()),
                  late_only_correct_vs_early=int(((late_p == y) & (early_p != y)).sum()),
                  labels_different_vs_late=int((early_p != late_p).sum()), scores_different_vs_late=int(np.any(early != late, axis=1).sum()))
    for name, rows in [('metrics.csv', metrics), ('per_class.csv', per_class), ('per_record.csv', per_record), ('directional.csv', directions)]:
        save_csv(name, rows)
    result = dict(scope=ROLE, base_and_late_logits_exact=True, frozen_transfer_only=True, test_previously_used=True,
                  patient_independence='UNKNOWN', training=False, image_forward=False, counts=counts,
                  source_sha256=common.HASHES)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(dict(counts=counts, metrics=metrics, directions=directions), indent=2))


if __name__ == '__main__':
    main()
