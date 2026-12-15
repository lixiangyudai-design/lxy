"""Fit one frozen-feature readout and a calibration-only probability blend."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from download_verified import SHA256


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
sys.path.insert(0, str(REPRO / 'module3_adaptive_temperature_20261207'))
from compare_pooling import current_inputs, historical_inputs
from compare import CLASSES, SCORES, SEVEN, common, digest


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_write(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, payload):
    with (HERE / name).open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)


def fit_readout(features, truth):
    with threadpool_limits(limits=2):
        scaler = StandardScaler().fit(features)
        head = LogisticRegression(C=1, solver='lbfgs', class_weight='balanced', max_iter=2000)
        head.fit(scaler.transform(features), truth)
    assert head.classes_.tolist() == [0, 1, 2, 3]
    assert head.coef_.shape == (4, 768) and head.n_iter_.max() < head.max_iter
    return scaler, head


def calibration_weight(base, new, truth):
    y = (np.arange(len(truth)), truth)
    p = softmax(base, axis=1)[y]
    q = softmax(new, axis=1)[y]
    difference = q - p

    def derivative(weight):
        mixture = (1. - weight) * p + weight * q
        return float(np.mean(-difference / mixture))

    if derivative(0.) >= 0:
        return 0.
    if derivative(1.) <= 0:
        return 1.
    return float(brentq(derivative, 0., 1., xtol=1e-13))


def mix(base, new, weight):
    if weight == 0.:
        return base.copy()
    return np.log((1. - weight) * softmax(base, axis=1) + weight * softmax(new, axis=1))


def analyze(cohort, roles, pack, inputs, scaler, head, weight):
    aligned, baseline, cfp, oct, _, _ = inputs
    ix = pack['split'] == roles
    truth = pack['labels'][ix]
    ids = pack['ids'][ix]
    np.testing.assert_array_equal(ids, aligned['ids'])
    np.testing.assert_array_equal(truth, aligned['labels'])
    np.testing.assert_array_equal(np.diff(pack['offsets'])[ix], aligned['counts'])
    new = head.decision_function(scaler.transform(pack['features'][ix].astype(np.float64)))
    base = baseline.astype(np.float64)
    final = mix(base, new, weight)
    base_top, new_top, final_top = (scores.argmax(1) for scores in (base, new, final))
    f_top, o_top = cfp.argmax(1), oct.argmax(1)
    missed_by_both = (base_top != truth) & (f_top != truth) & (o_top != truth)
    comparison = [('M1_M2', base), ('RetFiner_readout', new), ('M1_M2_plus_RetFiner', final)]
    metrics, by_class = [], []
    for arm, scores in comparison:
        summary, classes, _ = common.outcomes(cohort, '110', scores, truth, base)
        top = scores.argmax(1)
        metrics.append(dict(cohort=cohort, arm=arm, **{key: summary[key] for key in ('N', 'correct', *SEVEN, 'Log_Loss')},
                            corrected=summary['repaired_vs_EI'], harmed=summary['new_errors_vs_EI'],
                            both_branches_missed=int(missed_by_both.sum()),
                            corrected_among_both_missed=int((missed_by_both & (top == truth)).sum())))
        by_class.extend(dict(arm=arm, **{key: value for key, value in row.items() if key != 'combination'}) for row in classes)
    cases = [dict(cohort=cohort, id=rid, truth=CLASSES[truth[i]],
                  cfp=CLASSES[f_top[i]], oct=CLASSES[o_top[i]], both_branches_missed=bool(missed_by_both[i]),
                  base_pred=CLASSES[base_top[i]], retfiner_pred=CLASSES[new_top[i]], final_pred=CLASSES[final_top[i]],
                  **{f'{arm}_{label}':float(scores[i,j]) for arm, scores in comparison for j, label in enumerate(CLASSES)})
             for i, rid in enumerate(ids)]
    return metrics, by_class, cases


def main():
    receipt = read_json(HERE / 'validation_extraction_receipt.json')
    assert receipt['checkpoint_sha256'] == SHA256 and not receipt['formal_test_access']
    common.pin(HERE / 'validation_protocol.json', receipt['protocol_sha256'])
    common.pin(HERE / 'validation_extraction_receipt.json')
    common.pin(SCORES, 'f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b')
    pack = common.arrays(HERE / 'validation_features.npz', receipt['features_sha256'])
    assert pack['features'].shape == (688, 768) and len(set(pack['ids'])) == 688
    fit = pack['split'] == 'upstream_ids'
    cal = pack['split'] == 'calibration_ids'
    assert fit.sum() == 390 and cal.sum() == 97
    assert np.bincount(pack['labels'][fit], minlength=4).tolist() == [99, 12, 92, 187]
    scaler, head = fit_readout(pack['features'][fit].astype(np.float64), pack['labels'][fit])
    cal_y = pack['labels'][cal]
    with np.load(SCORES, allow_pickle=False) as history:
        np.testing.assert_array_equal(history['calibration_ids_ids'], pack['ids'][cal])
        np.testing.assert_array_equal(history['calibration_ids_labels'], cal_y)
        cal_base = history['calibration_ids_historical_module2'].astype(np.float64)
    cal_new = head.decision_function(scaler.transform(pack['features'][cal].astype(np.float64)))
    weight = calibration_weight(cal_base, cal_new, cal_y)
    with (HERE / 'validation_readout.npz').open('xb') as stream:
        np.savez_compressed(stream, classes=CLASSES, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                            coef=head.coef_, intercept=head.intercept_, fusion_weight=weight)
    write_json('validation_sealed_fit.json', dict(fit_records=int(fit.sum()), calibration_records=int(cal.sum()),
        head_parameters=head.coef_.size+head.intercept_.size, probability_weight_retfiner=weight,
        calibration_nll_baseline=float(common.log_loss(cal_y, softmax(cal_base, axis=1))),
        calibration_nll_combined=float(common.log_loss(cal_y, softmax(mix(cal_base, cal_new, weight), axis=1))),
        head_sha256=digest(HERE/'validation_readout.npz')))

    metrics, by_class, cases = [], [], []
    for cohort, roles, source, expected_correct, expected_ap in [
        ('historical122', 'development_ids', historical_inputs, 102, 0.8365050052133819),
        ('current_development79', 'current_development79', current_inputs, 68, 0.9501978558122135),
    ]:
        rows, classes, records = analyze(cohort, roles, pack, source(), scaler, head, weight)
        assert rows[0]['correct'] == expected_correct and abs(rows[0]['mAP'] - expected_ap) < 1e-12
        if cohort == 'current_development79':
            assert rows[0]['both_branches_missed'] == 8
        metrics.extend(rows)
        by_class.extend(classes)
        cases.extend(records)
    csv_write('validation_metrics.csv', metrics)
    csv_write('validation_per_class.csv', by_class)
    csv_write('validation_per_record.csv', cases)
    write_json('validation_evaluation_receipt.json', dict(formal_test_access=False, patient_independence='UNKNOWN',
        model_updates=0, sha256=common.HASHES, evaluation_script_sha256=digest(Path(__file__))))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
