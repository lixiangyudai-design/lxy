"""Independently recompute every metric and paired decision count from saved logits."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score


HERE = Path(__file__).resolve().parent
CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')


def read(name):
    with (HERE / name).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def main():
    records = read('per_record.csv')
    assert len(records) == len({r['record_id'] for r in records}) == 79
    target = np.array([CLASSES.index(r['truth']) for r in records])
    anchor = np.array([CLASSES.index(r['M1_M2_pred']) for r in records])
    per_class = {(r['arm'], r['label']):r for r in read('per_class.csv')}
    assert len(per_class) == 12
    checks = []
    for row in read('metrics.csv'):
        arm = row['arm']
        logits = np.array([[float(r[f'{arm}_{k}_logit']) for k in CLASSES] for r in records])
        probabilities = softmax(logits, axis=1)
        pred = probabilities.argmax(1)
        np.testing.assert_array_equal(pred, [CLASSES.index(r[arm+'_pred']) for r in records])
        matrix = confusion_matrix(target, pred, labels=np.arange(4))
        _, recall, _, _ = precision_recall_fscore_support(target, pred, labels=np.arange(4), zero_division=0)
        specificity = 1 - (matrix.sum(0) - matrix.diagonal()) / (len(target) - matrix.sum(1))
        mp, mr, f1, _ = precision_recall_fscore_support(target, pred, labels=np.arange(4), average='macro', zero_division=0)
        y = np.eye(4)[target]
        values = dict(Accuracy=np.mean(pred == target), Macro_Precision=mp, Macro_Recall=mr, Macro_F1=f1,
            mAP=average_precision_score(y, probabilities), mAUC=roc_auc_score(y, probabilities),
            mS2=np.mean(2 * recall * specificity / (recall + specificity)))
        diff = max(abs(float(row[k])-v) for k,v in values.items())
        assert diff < 1e-12 and int(row['correct']) == int(np.sum(pred == target))
        assert int(row['corrected_vs_M12']) == np.sum((pred == target) & (anchor != target))
        assert int(row['harmed_vs_M12']) == np.sum((pred != target) & (anchor == target))
        assert int(row['PCV_to_wet']) == matrix[2,3] and int(row['wet_to_PCV']) == matrix[3,2]
        for i, label in enumerate(CLASSES):
            assert [int(per_class[(arm, label)][f'pred_{k}']) for k in CLASSES] == matrix[i].tolist()
        checks.append(dict(arm=arm, confusion_matrix=matrix.tolist(), max_absolute_metric_difference=diff))
    with (HERE/'verification.json').open('x', encoding='utf-8') as stream:
        json.dump(checks, stream, indent=2)
    print('Three arms independently verified:', max(r['max_absolute_metric_difference'] for r in checks))


if __name__ == '__main__':
    main()
