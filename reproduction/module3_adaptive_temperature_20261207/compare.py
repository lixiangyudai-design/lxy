"""Compare fixed and cross-modal disagreement-dependent temperature scaling."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, rel_entr, softmax


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'module3_ped_readout_current_m12_dev79_20261201'))
from score_development import CLASSES, MATRIX, common, digest, rebuild_base

SCORES = ROOT / 'module3_mirage_matched_readout_20261130/predictions.npz'
RESULTS = ('M1_M2', 'fixed_temperature', 'disagreement_temperature')
SEVEN = ('Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'mAP', 'mAUC', 'mS2')


def write_csv(name, rows):
    with (HERE / name).open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, value):
    with (HERE / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def historical(role, native, bags):
    with np.load(SCORES, allow_pickle=False) as data:
        ids = data[f'{role}_ids']
        y = data[f'{role}_labels']
        logits = data[f'{role}_historical_module2']
    for source in native, bags:
        assert np.array_equal(ids, source['ids']) and np.array_equal(y, source['labels'])
    assert np.array_equal(native['counts'], np.diff(bags['offsets']))
    return dict(ids=ids, labels=y, logits=logits, cfp=native['f'], slices=bags['slice_scores'], offsets=bags['offsets'])


def disagreement(group):
    offsets = group['offsets']
    oct_means = np.stack([group['slices'][a:b].astype(np.float64).mean(0) for a, b in zip(offsets[:-1], offsets[1:])])
    p = softmax(group['cfp'].astype(np.float64), axis=1)
    q = softmax(oct_means, axis=1)
    mean = (p + q) / 2
    normalized = (rel_entr(p, mean) + rel_entr(q, mean)).sum(1) / (2 * np.log(2))
    assert np.isfinite(normalized).all() and np.all((-1e-12 <= normalized) & (normalized <= 1 + 1e-12))
    return np.clip(normalized, 0, 1)


def fit_inverse_temperature(logits, labels, design):
    logits = logits.astype(np.float64)
    target = logits[np.arange(len(labels)), labels]

    def objective(params):
        log_p = log_softmax(logits * (design @ params)[:, None], axis=1)
        loss = -log_p[np.arange(len(labels)), labels].mean()
        derivative = (np.exp(log_p) * logits).sum(1) - target
        return loss, design.T @ derivative / len(labels)

    result = minimize(objective, np.ones(design.shape[1]), method='L-BFGS-B', jac=True,
                      bounds=[(0.05, 10)] * design.shape[1], options=dict(ftol=1e-13, gtol=1e-9, maxiter=1000))
    assert result.success and np.isfinite(result.x).all(), result.message
    return result.x.tolist()


def calibration(scores, truth):
    probabilities = softmax(scores, axis=1)
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == truth
    bins = np.clip(np.searchsorted(np.linspace(0, 1, 16), confidence, side='left') - 1, 0, 14)
    ece = sum(abs(confidence[bins == i].sum() - correct[bins == i].sum()) for i in range(15)) / len(truth)
    nll = -log_softmax(scores, axis=1)[np.arange(len(truth)), truth].mean()
    return float(nll), float(ece)


def evaluate(role, group, fixed, adaptive):
    truth, baseline = group['labels'], group['logits'].astype(np.float64)
    distance = disagreement(group)
    adaptive_scale = np.column_stack((1 - distance, distance)) @ adaptive
    factors = (np.ones(len(truth)), np.full(len(truth), fixed[0]), adaptive_scale)
    metrics, class_metrics, scores = [], [], {}
    for name, scale in zip(RESULTS, factors):
        scores[name] = scaled = baseline * scale[:, None]
        np.testing.assert_array_equal(scaled.argmax(1), baseline.argmax(1))
        summary, classes, _ = common.outcomes(role, '110', scaled, truth, baseline)
        nll, ece = calibration(scaled, truth)
        metrics.append(dict(cohort=role, arm=name, **{key:summary[key] for key in ('N','correct',*SEVEN)}, NLL=nll, ECE=ece,
                            temperature_min=float((1 / scale).min()), temperature_max=float((1 / scale).max())))
        class_metrics.extend(dict(arm=name, **{key:val for key,val in row.items() if key != 'combination'}) for row in classes)
    records = [dict(cohort=role, record_id=rid, truth=CLASSES[truth[i]], disagreement=float(distance[i]),
                    **{f'{arm}_{label}_logit':float(values[i,j]) for arm,values in scores.items() for j,label in enumerate(CLASSES)})
               for i,rid in enumerate(group['ids'])]
    return metrics, class_metrics, records


def main():
    common.pin(HERE / 'protocol.json')
    common.pin(SCORES, 'f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b')
    calibration_group = historical('calibration_ids',
        common.arrays(ROOT / 'ei_m3_calibration97_pair_build_20261123/server_results/calibration97.npz', 'acebfa8b0f45ad2a74e284a0dacf20650c97b671ec91f818a6bcf2e1a30adedc'),
        common.arrays(ROOT / 'ei_m3_spatial_evidence_matched_20261123/server_results/calibration97_responses.npz', 'a83b178a5e7c99d6d107a0e429f7d638b70045cb99750c527c900f2c653ef33c'))
    assert len(set(calibration_group['ids'])) == 97
    distance = disagreement(calibration_group)
    logits, labels = calibration_group['logits'], calibration_group['labels']
    fixed = fit_inverse_temperature(logits, labels, np.ones((97,1)))
    adaptive = fit_inverse_temperature(logits, labels, np.column_stack((1-distance,distance)))
    write_json('sealed_fit.json', dict(fit_records=97, fixed_inverse_temperature=fixed, adaptive_inverse_temperature_endpoints=adaptive,
                                      protocol_sha256=digest(HERE/'protocol.json')))

    held_npz = common.arrays(ROOT / 'ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz', '166b2303b75263e72f44d95ccc950afde39764994f61f85d8a8f301f62002e34')
    held = historical('development_ids', held_npz, held_npz)
    pack = common.arrays(MATRIX / 'verified_remote/development79.npz', '7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7')
    branch = common.branch(pack, True)
    base, _ = rebuild_base(branch)
    current = dict(ids=pack['ids'], labels=pack['labels'], logits=base, cfp=branch['f'], slices=branch['slice_scores'], offsets=branch['offsets'])
    groups = [('historical122', held), ('current_development79', current)]
    metrics, per_class, cases = [], [], []
    for role, group in groups:
        assert len(group['ids']) == (122 if role == 'historical122' else 79)
        assert set(group['ids']).isdisjoint(calibration_group['ids'])
        measures, classes, records = evaluate(role, group, fixed, adaptive)
        metrics.extend(measures)
        per_class.extend(classes)
        cases.extend(records)
    for i, correct, ap in ((0,102,0.8365050052133819),(3,68,0.9501978558122135)):
        assert metrics[i]['correct'] == correct and abs(metrics[i]['mAP']-ap) < 1e-12
    write_csv('metrics.csv', metrics)
    write_csv('per_class.csv', per_class)
    write_csv('per_record.csv', cases)
    write_json('receipt.json', dict(same_argmax_all=True, fit_and_evaluation_id_disjoint=True, formal_test_access=False,
                                   model_forward=False, input_sha256=common.HASHES,
                                   code_sha256=digest(Path(__file__))))
    print(json.dumps(metrics,indent=2))


if __name__ == '__main__':
    main()
