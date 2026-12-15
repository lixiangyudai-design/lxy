"""Recompute all seven metrics directly from the saved per-record logits."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score


HERE = Path(__file__).resolve().parent
LABELS = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')


def read(name):
    with (HERE / name).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def count_and_score(records, arm):
    y = np.array([LABELS.index(row['truth']) for row in records])
    logits = np.array([[float(row[f'{arm}_{name}_logit']) for name in LABELS] for row in records])
    prob = softmax(logits, axis=1)
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(4))
    specificity = 1 - (cm.sum(0) - np.diag(cm)) / (len(y) - cm.sum(1))
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=np.arange(4), zero_division=0)
    s2 = 2 * recall * specificity / (recall + specificity)
    target = np.eye(4)[y]
    scores = dict(N=len(y), correct=int(np.sum(y == pred)), Accuracy=np.mean(y == pred),
                  Macro_Precision=precision.mean(), Macro_Recall=recall.mean(), Macro_F1=f1.mean(),
                  mAP=average_precision_score(target, prob), mAUC=roc_auc_score(target, prob), mS2=s2.mean())
    return scores, y, pred


def main():
    checks = []
    for scorefile, recordfile in [('metrics.csv', 'per_record.csv'), ('pooling_metrics.csv', 'pooling_per_record.csv')]:
        records = read(recordfile)
        for row in read(scorefile):
            subset = [item for item in records if item['cohort'] == row['cohort']]
            assert len(subset) == len({item['record_id'] for item in subset})
            scores, y, pred = count_and_score(subset, row['arm'])
            _, _, base = count_and_score(subset, 'M1_M2')
            delta = max(abs(float(row[name]) - value) for name, value in scores.items())
            assert delta < 1e-12
            corrected = int(np.sum((base != y) & (pred == y)))
            harmed = int(np.sum((base == y) & (pred != y)))
            if 'corrected' in row:
                assert corrected == int(row['corrected']) and harmed == int(row['harmed'])
            if scorefile == 'metrics.csv':
                np.testing.assert_array_equal(base, pred)
            changes = [dict(truth=LABELS[y[i]], before=LABELS[base[i]], after=LABELS[pred[i]]) for i in np.flatnonzero(base != pred)]
            checks.append(dict(cohort=row['cohort'], arm=row['arm'], maximum_absolute_difference=float(delta),
                               corrected=corrected, harmed=harmed, changes=changes))
    with (HERE / 'independent_checks.json').open('x', encoding='utf-8') as output:
        json.dump(checks, output, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
