"""Replay the fixed PCV protection on the previously scored formal Test."""

import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
PREVIOUS = REPRO / 'module3_retfiner_region_formal_test79_20261207'
RETFINER = REPRO / 'module3_retfiner_urfound_20261207'
sys.path.insert(0, str(RETFINER))
from evaluate_validation import CLASSES, SEVEN, common, digest


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rule = common.read(RETFINER / 'pcv_preservation_protocol.json', 'c2383497f18feea3c8849cb37eb3021ec9820d772ba7a6a459a2ad9cf55db5df')
    assert rule['no_threshold_or_parameter_fitting']
    receipt = common.read(PREVIOUS / 'formal_receipt.json')
    assert receipt['formal_test'] and receipt['model_updates'] == 0
    scores_path = PREVIOUS / 'per_record.csv'
    metrics_path = PREVIOUS / 'metrics.csv'
    records = read_csv(common.pin(scores_path, receipt['scores_sha256']))
    previous_metrics = {row['arm']:row for row in read_csv(common.pin(metrics_path, receipt['metrics_sha256']))}
    ids = [row['record_id'] for row in records]
    assert len(ids) == len(set(ids)) == 79
    y = np.array([CLASSES.index(row['truth']) for row in records])
    base, original = (np.array([[float(row[f'{arm}_{label}_logit']) for label in CLASSES] for row in records])
                      for arm in ('M1_M2', 'M1_M2_RetFiner_region'))
    base_top, original_top = base.argmax(1), original.argmax(1)
    protect = (base_top == CLASSES.index('pcv')) & (original_top == CLASSES.index('wet_amd'))
    final = np.where(protect[:, None], base, original)
    np.testing.assert_array_equal(final.argmax(1) != original_top, protect)
    np.testing.assert_array_equal(final[protect], base[protect])
    np.testing.assert_array_equal(final[~protect], original[~protect])

    arms = [('M1_M2', base), ('M1_M2_RetFiner_region', original), ('M1_M2_RetFiner_PCV_protection', final)]
    metrics, classes = [], []
    for arm, scores in arms:
        summary, by_class, _ = common.outcomes('formal_test79', '110', scores, y, base)
        pred = scores.argmax(1)
        if arm in previous_metrics:
            assert int(previous_metrics[arm]['correct']) == summary['correct']
            assert all(float(previous_metrics[arm][key]) == summary[key] for key in SEVEN)
        metrics.append(dict(arm=arm, **{key:summary[key] for key in ('N','correct',*SEVEN,'PCV_recall','wet_recall','PCV_to_wet','wet_to_PCV')},
            corrected_vs_M12=int(np.sum((base_top != y) & (pred == y))), harmed_vs_M12=int(np.sum((base_top == y) & (pred != y))),
            corrected_vs_previous_M3=int(np.sum((original_top != y) & (pred == y))), harmed_vs_previous_M3=int(np.sum((original_top == y) & (pred != y)))))
        classes.extend(dict(arm=arm, **{k:v for k,v in row.items() if k!='combination'}) for row in by_class)
    output = [dict(record_id=rid, truth=CLASSES[y[i]], pcv_protection=bool(protect[i]),
        **{arm+'_pred':CLASSES[values[i].argmax()] for arm,values in arms},
        **{f'{arm}_{label}_logit':float(values[i,j]) for arm,values in arms for j,label in enumerate(CLASSES)})
        for i,rid in enumerate(ids)]
    write_csv(HERE/'metrics.csv', metrics)
    write_csv(HERE/'per_class.csv', classes)
    write_csv(HERE/'per_record.csv', output)
    write_csv(HERE/'protected_records.csv', [row for i,row in enumerate(output) if protect[i]])

    spec = importlib.util.spec_from_file_location('replay_verify', PREVIOUS / 'verify_metrics.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verifier.HERE = HERE
    verifier.main()

    with (HERE/'receipt.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(scope='Post hoc replay of the same 79 formal Test records after failure mode inspection',
            model_forward=False, optimizer_updates=0, no_rule_tuned_in_replay=True, protected=int(protect.sum()),
            restored_correct_pcv=int((protect & (y==2)).sum()), blocked_true_wet_repairs=int((protect & (y==3)).sum()),
            wrong_to_wrong_reversions=int((protect & ~np.isin(y,(2,3))).sum()),
            inputs=common.HASHES, outputs_sha256={p:digest(HERE/p) for p in ('metrics.csv','per_record.csv','verification.json')}),
            stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
