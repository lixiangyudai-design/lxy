"""Select a conservative blend by net corrections on the pinned calibration cohort."""

import csv
import json

import numpy as np
from scipy.special import softmax

from evaluate_validation import CLASSES, HERE, SCORES, SEVEN, common, csv_write, digest, mix, read_json, write_json


def read_csv(name):
    with (HERE / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    old_receipt = read_json(HERE / 'validation_evaluation_receipt.json')
    old_fit = read_json(HERE / 'validation_sealed_fit.json')
    assert old_receipt['formal_test_access'] is False
    source = HERE / 'validation_features.npz'
    common.pin(source, read_json(HERE / 'validation_extraction_receipt.json')['features_sha256'])
    head = HERE / 'validation_readout.npz'
    common.pin(head, old_fit['head_sha256'])
    common.pin(SCORES, 'f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b')
    with np.load(source, allow_pickle=False) as data, np.load(head, allow_pickle=False) as model, np.load(SCORES, allow_pickle=False) as archive:
        cal = data['split'] == 'calibration_ids'
        truth = data['labels'][cal]
        np.testing.assert_array_equal(data['ids'][cal], archive['calibration_ids_ids'])
        np.testing.assert_array_equal(truth, archive['calibration_ids_labels'])
        assert tuple(model['classes']) == CLASSES
        base = archive['calibration_ids_historical_module2'].astype(np.float64)
        x = data['features'][cal].astype(np.float64)
        candidate = ((x - model['scaler_mean']) / model['scaler_scale']) @ model['coef'].T + model['intercept']
    assert len(truth) == 97
    p, q = softmax(base, axis=1), softmax(candidate, axis=1)
    grid = np.arange(101, dtype=np.float64) / 100
    old_correct = base.argmax(1) == truth
    rows = []
    for weight in grid:
        correct = ((1 - weight) * p + weight * q).argmax(1) == truth
        rows.append(dict(weight=weight, correct=int(correct.sum()), corrected=int((~old_correct & correct).sum()),
                         harmed=int((old_correct & ~correct).sum())))
    # Grid is sorted from least to most reliance on the extra branch.
    chosen = max(rows, key=lambda row: row['correct'])
    csv_write('correction_calibration_grid.csv', rows)
    write_json('correction_sealed_fit.json', dict(rule='maximize correct count on calibration97; lowest weight breaks ties',
        previous_weight=old_fit['probability_weight_retfiner'], baseline_correct=int(old_correct.sum()), chosen=chosen,
        occurrences_of_best_correct_count=sum(row['correct'] == chosen['correct'] for row in rows),
        evaluation_labels_used_to_select=False, formal_test_access=False, input_sha256=common.HASHES))

    # Evaluate the single sealed alternative on the same frozen scores as the earlier run.
    weight = chosen['weight']
    prior_metrics = {(row['cohort'], row['arm']):row for row in read_csv('validation_metrics.csv')}
    records = read_csv('validation_per_record.csv')
    rows, changes = [], []
    for cohort in ('historical122', 'current_development79'):
        group = [row for row in records if row['cohort'] == cohort]
        truth = np.array([CLASSES.index(row['truth']) for row in group])
        def logits(arm):
            return np.array([[float(row[f'{arm}_{label}']) for label in CLASSES] for row in group])

        base, candidate = logits('M1_M2'), logits('RetFiner_readout')
        previous = logits('M1_M2_plus_RetFiner')
        final = mix(base, candidate, weight)
        np.testing.assert_array_equal(previous, mix(base, candidate, old_fit['probability_weight_retfiner']))
        target = np.array([row['both_branches_missed'] == 'True' for row in group])
        for arm, scores in [('M1_M2', base), ('M1_M2_plus_RetFiner', previous), ('correction_calibrated', final)]:
            summary, _, _ = common.outcomes(cohort, '110', scores, truth, base)
            if arm != 'correction_calibrated':
                assert all(abs(summary[k]-float(prior_metrics[(cohort, arm)][k])) < 1e-12 for k in SEVEN)
            pred = scores.argmax(1)
            rows.append(dict(cohort=cohort, arm=arm, **{k: summary[k] for k in ('N','correct',*SEVEN,'PCV_recall','wet_recall',
                'PCV_to_wet','wet_to_PCV','Log_Loss')}, corrected=summary['repaired_vs_EI'], harmed=summary['new_errors_vs_EI'],
                corrected_among_both_missed=int((target & (pred == truth)).sum())))
        for case, top, result in zip(group, base.argmax(1), final.argmax(1)):
            if top != result:
                changes.append(dict(cohort=cohort, id=case['id'], truth=case['truth'], baseline=CLASSES[top],
                                    previous=case['final_pred'], modified=CLASSES[result]))
    csv_write('correction_calibration_comparison.csv', rows)
    if changes:
        csv_write('correction_calibration_changes.csv', changes)
    print(json.dumps(dict(chosen=chosen, evaluation=rows), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
