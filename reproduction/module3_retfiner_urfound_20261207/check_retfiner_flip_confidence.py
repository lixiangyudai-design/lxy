"""Test one fixed confidence veto on the sealed RetFiner probability blend."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from calibrate_for_corrections import read_csv
from evaluate_validation import CLASSES, HERE, SCORES, SEVEN, common, csv_write, digest, mix, read_json, write_json
from compare import fit_inverse_temperature


def calibration_scores():
    sealed = read_json(HERE / 'correction_sealed_fit.json')
    for path, expected in sealed['input_sha256'].items():
        common.pin(HERE.parent.parent / path, expected)
    with (np.load(HERE / 'validation_features.npz', allow_pickle=False) as data,
          np.load(HERE / 'validation_readout.npz', allow_pickle=False) as model,
          np.load(SCORES, allow_pickle=False) as archive):
        picked = data['split'] == 'calibration_ids'
        truth = data['labels'][picked]
        np.testing.assert_array_equal(truth, archive['calibration_ids_labels'])
        np.testing.assert_array_equal(data['ids'][picked], archive['calibration_ids_ids'])
        assert tuple(model['classes']) == CLASSES and len(truth) == 97
        base = archive['calibration_ids_historical_module2'].astype(np.float64)
        features = (data['features'][picked].astype(np.float64) - model['scaler_mean']) / model['scaler_scale']
        extra = features @ model['coef'].T + model['intercept']
    return base, extra, truth, sealed['chosen']['weight']


def confidence_veto(base, extra, weight, inverse):
    mixed = mix(base, extra, weight)
    original, proposed = base.argmax(1), mixed.argmax(1)
    rows = np.arange(len(base))
    base_confidence = softmax(base * inverse[0], axis=1)[rows, original]
    extra_confidence = softmax(extra * inverse[1], axis=1)[rows, proposed]
    delta = extra_confidence - base_confidence
    proposed_flip = original != proposed
    veto = proposed_flip & (delta <= 0)
    final = np.where(veto[:, None], base, mixed)
    np.testing.assert_array_equal(final[~veto], mixed[~veto])
    np.testing.assert_array_equal(final[veto], base[veto])
    return mixed, final, proposed_flip, veto, base_confidence, extra_confidence, delta


def audit_switch(cohort, ids, truth, base, extra, weight, inverse):
    mixed, final, proposed, veto, p_base, p_extra, delta = confidence_veto(base, extra, weight, inverse)
    top_old, top_new = base.argmax(1), mixed.argmax(1)
    repair = proposed & (top_old != truth) & (top_new == truth)
    harm = proposed & (top_old == truth) & (top_new != truth)
    lateral = proposed & ~(repair | harm)
    eligible = repair | harm
    auc = float(roc_auc_score(repair[eligible], delta[eligible])) if repair.any() and harm.any() else None
    summary = dict(cohort=cohort, proposals=int(proposed.sum()), repairs=int(repair.sum()), harms=int(harm.sum()),
                   wrong_to_wrong=int(lateral.sum()), vetoed_repairs=int((veto & repair).sum()),
                   vetoed_harms=int((veto & harm).sum()), vetoed_wrong_to_wrong=int((veto & lateral).sum()),
                   proposal_auc=auc, median_gap_repair=float(np.median(delta[repair])) if repair.any() else None,
                   median_gap_harm=float(np.median(delta[harm])) if harm.any() else None)
    cases = [dict(cohort=cohort, record_id=ids[i], truth=CLASSES[truth[i]], original=CLASSES[top_old[i]],
                  proposed=CLASSES[top_new[i]], outcome='repair' if repair[i] else 'harm' if harm[i] else 'wrong_to_wrong',
                  vetoed=bool(veto[i]), original_calibrated_probability=float(p_base[i]),
                  retfiner_calibrated_proposed_probability=float(p_extra[i]), confidence_gap=float(delta[i]))
             for i in np.flatnonzero(proposed)]
    return mixed, final, summary, cases


def main():
    common.pin(Path(__file__))
    common.pin(HERE / 'correction_sealed_fit.json')
    base, extra, truth, weight = calibration_scores()
    design = np.ones((len(truth), 1))
    inverse = [fit_inverse_temperature(scores, truth, design)[0] for scores in (base, extra)]
    write_json('confidence_veto_sealed.json', dict(inverse_temperatures=inverse, weight=weight, calibration_records=len(truth),
        rule='For a blend flip, accept if calibrated RetFiner probability of the proposed class exceeds calibrated base probability of the original class. When vetoed, return original logits exactly. Preserve blended logits on all other rows.',
        evaluation_labels_used=False, formal_test_access=False, input_sha256=common.HASHES))

    previous = {(row['cohort'], row['arm']): row for row in read_csv('correction_calibration_comparison.csv')}
    records = read_csv('validation_per_record.csv')
    metrics, summary_rows, case_rows, predictions = [], [], [], []
    for role in ('historical122', 'current_development79'):
        cohort = [row for row in records if row['cohort'] == role]
        truth = np.array([CLASSES.index(row['truth']) for row in cohort])
        ids = [row['id'] for row in cohort]
        base, extra = (np.array([[float(row[f'{arm}_{label}']) for label in CLASSES] for row in cohort])
                       for arm in ('M1_M2', 'RetFiner_readout'))
        mixed, final, summary, cases = audit_switch(role, ids, truth, base, extra, weight, inverse)
        prior = previous[(role, 'correction_calibrated')]
        assert (summary['repairs'], summary['harms']) == (int(prior['corrected']), int(prior['harmed']))
        summary_rows.append(summary)
        case_rows.extend(cases)
        targeted = np.array([row['both_branches_missed'] == 'True' for row in cohort])
        arms = [('M1_M2', base), ('correction_calibrated', mixed), ('confidence_veto', final)]
        for arm, scores in arms:
            values, _, _ = common.outcomes(role, '110', scores, truth, base)
            if arm in ('M1_M2', 'correction_calibrated'):
                assert all(abs(values[k] - float(previous[(role, arm)][k])) < 1e-12 for k in SEVEN)
            metrics.append(dict(cohort=role, arm=arm, **{k: values[k] for k in ('N', 'correct', *SEVEN, 'PCV_recall',
                'wet_recall', 'PCV_to_wet', 'wet_to_PCV')}, corrected=values['repaired_vs_EI'], harmed=values['new_errors_vs_EI'],
                corrected_among_both_missed=int((targeted & (scores.argmax(1) == truth)).sum())))
        predictions.extend(dict(cohort=role, record_id=rid, truth=CLASSES[truth[i]],
            **{f'{arm}_{label}': float(scores[i,j]) for arm, scores in arms for j, label in enumerate(CLASSES)})
            for i, rid in enumerate(ids))
    csv_write('confidence_veto_metrics.csv', metrics)
    csv_write('confidence_veto_diagnostics.csv', summary_rows)
    csv_write('confidence_veto_cases.csv', case_rows)
    csv_write('confidence_veto_scores.csv', predictions)
    write_json('confidence_veto_receipt.json', dict(scope='historical122 and current_development79', model_forward=False,
        formal_test_access=False, sha256={name: digest(HERE / name) for name in ('validation_per_record.csv',
            'correction_calibration_comparison.csv', 'confidence_veto_scores.csv', 'confidence_veto_metrics.csv')}))


if __name__ == '__main__':
    main()
