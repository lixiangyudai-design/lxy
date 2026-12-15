"""Verify a completed downloaded CWA comparison using its frozen score arrays."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'demo_metric_audit_20261022'))
from single_label_metrics import CLASS_NAMES, evaluate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directory = HERE / 'verified_remote'
    events = [json.loads(line) for line in (HERE / 'connection.jsonl').read_text().splitlines()]
    retrieved = next(e for e in reversed(events) if e['event'] == 'retrieved')
    assert all(sha(directory / filename) == value for filename, value in retrieved['hashes'].items())
    completed = json.loads((directory / 'completed.json').read_text())
    zero = json.loads((directory / 'zero_equivalence.json').read_text())
    plan = json.loads((HERE / 'protocol.json').read_text())
    assert zero['status'] == 'PASS' and zero['native_and_zero_cwa_max_abs_difference'] == 0
    assert completed['formal_test_read'] is False
    assert {arm: v['updates'] for arm, v in completed['stages'].items()} == dict.fromkeys(plan['arms'][1:], plan['updates_per_arm'])
    assert sha(HERE / 'development_reference.npz') == plan['development_reference_SHA256']
    with np.load(HERE / 'development_reference.npz', allow_pickle=False) as p, np.load(directory / 'predictions.npz', allow_pickle=False) as q:
        for key in ('ids', 'labels', 'm1_switched'):
            assert np.array_equal(q[key], p[key])
        y = q['labels']
        result = {arm: evaluate(q[arm+'_final'], y)['metrics']['softmax'] for arm in plan['arms']}
        correct = {arm: q[arm+'_final'].argmax(1) == y for arm in plan['arms']}
    base = correct['frozen_baseline']
    assert int(base.sum()) == 68
    with (directory / 'metrics.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            arm = row['arm']
            ok = correct[arm]
            assert int(row['correct']) == int(ok.sum())
            assert int(row['repaired']) == int((ok & ~base).sum()) and int(row['harmed']) == int((~ok & base).sum())
            for name in ('accuracy', 'Precision', 'Recall', 'F1', 'mAP', 'mAUC', 'mS2'):
                assert abs(float(row[name]) - result[arm][name]) < 1e-12
    with (directory / 'per_class.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            arm = row['arm']
            c = CLASS_NAMES.index(row['class_name'])
            expected = result[arm]['confusion_matrix'][c]
            assert [int(row['pred_'+k]) for k in CLASS_NAMES] == expected
            assert int(row['support']) == sum(expected)
    print('PASS download hashes, 79-record alignment, seven metrics, correction counts, class confusion and step budget')


if __name__ == '__main__':
    main()
