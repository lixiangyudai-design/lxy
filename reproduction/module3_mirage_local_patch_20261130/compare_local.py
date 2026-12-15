"""Fit the single matched local OCT head and score a frozen baseline replay."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / 'protocol.json').read_text())
PRIOR = HERE.parent / PLAN['prior_run']
sys.path.insert(0, str(PRIOR))
from score import arrays, certified, ei_inputs, fit_head, read
from score import sha

NAMES = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
BASELINE = 'historical_protected_M3'
GLOBAL = 'MIRAGE_OCT_linear'
LOCAL = 'MIRAGE_OCT_top4_patch'
ROLES = ['calibration_ids', 'development_ids']


def table(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(scores, y):
    assert scores.shape == (len(y), 4) and np.isfinite(scores).all()
    probabilities = softmax(scores.astype(np.float64), axis=1)
    pred = probabilities.argmax(1)
    assert np.array_equal(pred, scores.argmax(1))
    cm = confusion_matrix(y, pred, labels=range(4))
    true_positive = cm.diagonal()
    n_true, n_predicted = cm.sum(1), cm.sum(0)
    precision = np.divide(true_positive, n_predicted, out=np.zeros(4), where=n_predicted != 0)
    recall = true_positive / n_true
    f1 = 2 * true_positive / (n_true + n_predicted)
    specificity = 1 - (n_predicted - true_positive) / (len(y) - n_true)
    s2 = 2 * recall * specificity / (recall + specificity)
    ap = average_precision_score(np.eye(4)[y], probabilities, average=None)
    auc = roc_auc_score(np.eye(4)[y], probabilities, average=None)
    per_class = dict(Precision=precision, Recall=recall, F1=f1, S2=s2, AP=ap, AUC=auc)
    overall = dict(accuracy=float((pred == y).mean()), Precision=float(precision.mean()),
                   Recall=float(recall.mean()), F1=float(f1.mean()), mS2=float(s2.mean()),
                   mAP=float(ap.mean()), mAUC=float(auc.mean()))
    return pred, cm, overall, per_class


def directional(y, base_pred, logits, role, arm, source, target):
    changed = (base_pred == source) & (logits.argmax(1) == target)
    repairs, harms = changed & (y == target), changed & (y == source)
    others = changed & ~(repairs | harms)
    margin = logits[:, target] - logits[:, source]
    good, bad = margin[repairs], margin[harms]
    # Count harms encountered at the fifth repair, treating tied harms conservatively.
    fifth = np.sort(good)[-5] if len(good) >= 5 else None
    joint_count = len(good) * len(bad)
    wins = int((good[:, None] > bad).sum())
    ties = int((good[:, None] == bad).sum())
    return dict(role=role, arm=arm, direction=NAMES[source]+'_to_'+NAMES[target],
                proposals=int(changed.sum()), repairs=int(repairs.sum()), harms=int(harms.sum()),
                wrong_to_wrong=int(others.sum()), margin_auc=(wins + 0.5 * ties) / joint_count if joint_count else None,
                harms_before_or_tied_at_five_repairs=int((bad >= fifth).sum()) if fifth is not None else None)


def main():
    source_hashes = {}
    prior_plan = read(certified(PRIOR / 'protocol.json', PLAN['prior_protocol_sha256'], source_hashes))
    prior_verify = read(certified(PRIOR / 'verification.json', PLAN['prior_verification_sha256'], source_hashes))
    prior_predictions = arrays(PRIOR / 'predictions.npz', prior_verify['predictions_SHA256'], source_hashes)
    prior_head = arrays(PRIOR / f'{GLOBAL}.npz', PLAN['global_head_sha256'], source_hashes)
    extraction = read(HERE / 'extraction_receipt.json')
    assert extraction['protocol_SHA256'] == sha(HERE / 'protocol.json')
    assert extraction['global_replay_exact'] and not extraction['official_test_read']
    features = arrays(HERE / 'local_features.npz', extraction['feature_file_SHA256'], source_hashes)
    split_file = PRIOR.parent / 'ei_correction_calibration_protocol_20261118' / 'split_execution.json'
    split = read(certified(split_file, prior_plan['split_SHA256'], source_hashes))
    ei = ei_inputs(prior_plan, split, source_hashes)
    cursor = 0
    feature_by_role = {}
    for role, size in prior_plan['roles'].items():
        assert features['ids'][cursor:cursor+size].tolist() == split[role] == ei[role]['ids'].tolist()
        np.testing.assert_array_equal(features['counts'][cursor:cursor+size], ei[role]['counts'])
        feature_by_role[role] = {key: features[key][cursor:cursor+size].astype(np.float64)
                                 for key in ('mean', 'replay_global')}
        cursor += size
    assert cursor == len(features['ids']) == 609

    fit = 'upstream_ids'
    train_y = ei[fit]['labels']
    assert np.bincount(train_y).tolist() == [99, 12, 92, 187]
    norm, head = fit_head(feature_by_role[fit]['replay_global'], train_y)
    refit = dict(center=norm.mean_, scale=norm.scale_, coefficient=head.coef_, intercept=head.intercept_)
    for key, values in refit.items():
        np.testing.assert_array_equal(prior_head[key], values, err_msg=key)
    for role in ROLES:
        for key in ('ids', 'labels'):
            np.testing.assert_array_equal(prior_predictions[f'{role}_{key}'], ei[role][key])
        replay = head.decision_function(norm.transform(feature_by_role[role]['replay_global']))
        np.testing.assert_array_equal(replay, prior_predictions[f'{role}_{GLOBAL}'])

    norm, head = fit_head(feature_by_role[fit]['mean'], train_y)
    metrics, classes, directions, per_record, payload = [], [], [], [], {}
    for role in ROLES:
        y = ei[role]['labels']
        ids = ei[role]['ids']
        score_by_arm = {arm: prior_predictions[f'{role}_{arm}'] for arm in (BASELINE, GLOBAL)}
        score_by_arm[LOCAL] = head.decision_function(norm.transform(feature_by_role[role]['mean']))
        anchor_pred = score_by_arm[BASELINE].argmax(1)
        arm_pred = {}
        for arm, scores in score_by_arm.items():
            pred, cm, overall, per_class = evaluate(scores, y)
            arm_pred[arm] = pred
            metrics.append(dict(role=role, arm=arm, N=len(y), correct=int((pred == y).sum()), **overall))
            for i, name in enumerate(NAMES):
                classes.append(dict(role=role, arm=arm, cls=name, N=int(cm[i].sum()), correct=int(cm[i,i]),
                                    **{k:v[i] for k,v in per_class.items()}, **dict(zip(NAMES, cm[i].tolist()))))
            if arm != BASELINE:
                for source,target in ((3,2),(2,3)):
                    directions.append(directional(y, anchor_pred, scores, role, arm, source, target))
            payload[f'{role}_{arm}'] = scores
        payload[f'{role}_ids'], payload[f'{role}_labels'] = ids, y
        for i, rid in enumerate(ids):
            per_record.append(dict(role=role, record_id=rid, truth=NAMES[y[i]],
                                   **{arm:NAMES[p[i]] for arm,p in arm_pred.items()}))

    by_direction = {(r['role'],r['arm']):r for r in directions if r['direction']=='wet_amd_to_pcv'}
    local_122, global_122 = (by_direction[(ROLES[1], arm)] for arm in (LOCAL, GLOBAL))
    local_97, global_97 = (by_direction[(ROLES[0], arm)] for arm in (LOCAL, GLOBAL))
    assert [(r['repairs'],r['harms']) for r in (global_97,global_122)] == [(5,8),(5,18)]
    by_metrics = {(r['role'],r['arm']):r for r in metrics}
    checks = dict(keep_122_pcv_repairs=local_122['repairs'] >= global_122['repairs'],
                  reduce_122_wet_harms=local_122['harms'] < global_122['harms'],
                  keep_97_pcv_repairs_and_no_more_wet_harms=local_97['repairs'] >= global_97['repairs']
                  and local_97['harms'] <= global_97['harms'])
    for k in ('accuracy','F1','mAP'):
        checks[f'preserve_122_{k}'] = by_metrics[(ROLES[1],LOCAL)][k] >= by_metrics[(ROLES[1],GLOBAL)][k]
    for name, rows in [('metrics.csv',metrics),('per_class.csv',classes),
                       ('directed_repairs_harms.csv',directions),('per_record.csv',per_record)]:
        table(name, rows)
    prediction_path = HERE / 'predictions.npz'
    with prediction_path.open('xb') as file:
        np.savez_compressed(file, **payload)
    with (HERE/'local_head.npz').open('xb') as file:
        np.savez_compressed(file, center=norm.mean_, scale=norm.scale_,
                            coefficient=head.coef_, intercept=head.intercept_)
    receipt = dict(checks=checks, primary_pass=checks['keep_122_pcv_repairs'] and checks['reduce_122_wet_harms'],
                   all_gates_pass=all(checks.values()), global_refit_exact=True, head_parameters=int(head.coef_.size + head.intercept_.size),
                   holdout_sizes=[97,122], official_test_read=False, selector_fitted=False, cutoff_tuned=False,
                   source_SHA256=source_hashes, saved_logits_SHA256=sha(prediction_path))
    with (HERE/'comparison_receipt.json').open('x',encoding='utf-8') as file:
        json.dump(receipt,file,indent=2)
    print(json.dumps(dict(checks=checks, metrics=metrics, directions=directions), indent=2))


if __name__ == '__main__':
    main()
