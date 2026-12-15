"""Audit the frozen Patch head and archived current-chain decision changes."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
ARCHIVE = REPRO / 'ei_current_m12_previous_m3_20261130'
FIT = REPRO / 'ei_m3_spatial_evidence_matched_20261123'
HOLD = REPRO / 'ei_m3_flip_only_holdout122_20261123'
CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
BASE, FULL = 'current_M1_M2', 'current_M1_M2_previous_M3'
SOURCES = {}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def pin(path, expected=None):
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    assert expected is None or digest == expected, path
    SOURCES[str(path.relative_to(REPRO))] = digest
    return path


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    with (HERE / name).open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_head():
    sys.path.insert(0, str(HOLD))
    from evaluate import verify_sources, original

    recipe = read_json(pin(HOLD / 'protocol.json'))
    ancestors, head = verify_sources()
    assert ancestors == recipe['frozen_ancestors'] and len(head['coefficients']) == 8
    pin(FIT / 'fit.py', ancestors['feature_code_sha256'])
    locked = read_json(pin(FIT / 'fit_sealed.json', ancestors['fit_sealed_sha256']))
    roster = read_json(pin(REPRO / 'ei_correction_calibration_protocol_20261118/split_execution.json', ancestors['split_sha256']))
    export = read_json(pin(FIT / 'server_results/export_complete.json'))
    historical = read_json(pin(HOLD / 'server_results/export_complete.json'))
    backbone = read_json(pin(original.PRIOR / 'server_results/backbone_completed.json'))
    assert export['frozen_state_SHA256'] == historical['frozen_state_SHA256'] == ancestors['frozen_model_state_sha256']
    assert export['checkpoint_sha256'] == historical['checkpoint_sha256'] == ancestors['ei_checkpoint_sha256']
    assert export['adapter_sha256'] == historical['adapter_sha256'] == ancestors['adapter_checkpoint_sha256']
    output, seen = [], set()
    for role, group, source_name, n in (
        ('upstream_unique', 'upstream_ids', 'fit390.npz', 390),
        ('calibration97', 'calibration_ids', 'calibration97.npz', 97),
        ('development122', 'development_ids', None, 122),
    ):
        if source_name is None:
            entry = historical['exports'][role]
            bag = original.arrays(pin(HOLD / 'server_results' / entry['path'], entry['sha256']), entry['sha256'])
            data = bag
        else:
            entry = export['exports'][role]
            pin(FIT / 'server_results' / entry['path'], entry['sha256'])
            pin(original.PRIOR / 'server_results' / source_name, entry['baseline_sha256'])
            bag, data = original.load_role(role, source_name, n, export, backbone)
        assert bag['ids'].tolist() == roster[group] and len(set(bag['ids'])) == n
        assert seen.isdisjoint(bag['ids'])
        seen.update(bag['ids'])
        labels, base = data['labels'], data['base']
        assert np.array_equal(bag['labels'], labels)
        feat = original.views(bag)['permuted_layout']
        raw = ((feat - head['mean']) / head['scale']) @ head['coefficients'] + head['intercept']
        eligible = original.eligible(base)
        pair = np.isin(labels, [2, 3])
        assert np.isfinite(raw).all()
        for subset, mask in [('binary_labels_and_top2', pair & eligible), ('all_binary_labels', pair)]:
            y = labels[mask] == 2
            if role == 'upstream_unique' and subset == 'binary_labels_and_top2':
                assert int(y.sum()) == locked['fit_effective']['pcv']
                assert int((~y).sum()) == locked['fit_effective']['wet']
            margin = base[mask, 2].astype(np.float64) - base[mask, 3]
            output.append(dict(role=role, subset=subset, total=len(y), pcv=int(y.sum()), wet=int((~y).sum()),
                               head_auc=roc_auc_score(y, raw[mask]),
                               head_balanced_accuracy=balanced_accuracy_score(y, raw[mask] > 0),
                               base_binary_auc=roc_auc_score(y, margin),
                               sum_margin_binary_auc=roc_auc_score(y, margin + raw[mask])))
    return output


def evaluate_archived():
    rows = read_csv(pin(ARCHIVE / 'per_record.csv', '2247ea6ac7dfc4f84eaf84e9076c220dbe7c302d7a9e27ab383c5b218b036047'))
    classes = read_csv(pin(ARCHIVE / 'per_class_metrics.csv', '0b7b82746d84b1357b07d7c6abb8fbef9f007d3920000c92bb3aab773c4e8532'))
    overall = read_csv(pin(ARCHIVE / 'overall_metrics.csv', '4d1964eb58e0ec925b88bd8a95419390857e3cf96938820bef60ff04656b3f48'))
    directions, ap_rows, assessments, deltas = [], [], [], []
    for cohort in ('development79', 'formal_test79'):
        group = [row for row in rows if row['split'] == cohort]
        assert len(group) == len({row['record_id'] for row in group}) == 79
        idx = {name: i for i, name in enumerate(CLASSES)}
        truth, before, after = (np.array([idx[r[k]] for r in group]) for k in ('truth', BASE+'_prediction', FULL+'_prediction'))
        flag = {key: np.array([row[key] == 'True' for row in group]) for key in
                ('m3_proposed', 'm3_confirmed', 'm3_blocked_by_m2', 'm3_applied')}
        proposed, confirmed, blocked, applied = flag.values()
        assert np.array_equal(applied, confirmed & ~blocked)
        assert np.array_equal(applied, before != after) and np.all(np.isin(before[proposed], [2, 3]))
        after_proposal = np.where(proposed, 5 - before, before)
        assert np.array_equal(after[applied], after_proposal[applied])
        z = [np.array([[float(row[f'{variant}_{label}_logit']) for label in CLASSES] for row in group]) for variant in (BASE, FULL)]
        assert np.array_equal(z[0][~applied], z[1][~applied])
        eligible = z[0][:, 2:].min(1) > z[0][:, :2].max(1)
        assert np.all(eligible[proposed])
        for source, target in [(2, 3), (3, 2)]:
            possibilities = (before == source) & (truth == target)
            d = proposed & (before == source)
            directions.append(dict(cohort=cohort, from_class=CLASSES[source], to_class=CLASSES[target],
                                   baseline_opportunities=int(possibilities.sum()), top2_opportunities=int((possibilities & eligible).sum()),
                                   proposed=int(d.sum()), proposed_repairs=int((d & possibilities).sum()),
                                   proposed_harms=int((d & (before == truth)).sum()), proposed_wrong_to_wrong=int((d & (truth < 2)).sum()),
                                   confirmed=int((d & confirmed).sum()), blocked=int((d & blocked).sum()), applied=int((d & applied).sum()),
                                   applied_repairs=int((d & applied & possibilities).sum()),
                                   applied_harms=int((d & applied & (before == truth)).sum()),
                                   applied_wrong_to_wrong=int((d & applied & (truth < 2)).sum())))
        p, q = (softmax(a, axis=1) for a in z)
        for label, a in idx.items():
            result = {'cohort': cohort, 'label': label}
            for metric, evaluate in [('AP', average_precision_score), ('AUC', roc_auc_score)]:
                lhs, rhs = (float(evaluate(truth == a, prob[:, a])) for prob in (p, q))
                for value, variant in [(lhs, BASE), (rhs, FULL)]:
                    ref = next(row for row in classes if (row['split'], row['variant'], row['label']) == (cohort, variant, label))
                    assert abs(value - float(ref[metric])) < 1e-12
                result.update({f'{metric}_before': lhs, f'{metric}_after': rhs, f'{metric}_delta': rhs - lhs})
            ap_rows.append(result)
        fixed_metrics = [next(r for r in overall if (r['split'], r['variant']) == (cohort, variant)) for variant in (BASE, FULL)]
        for metric in ('correct', 'Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'mAP', 'mAUC', 'mS2'):
            lhs, rhs = (float(row[metric]) for row in fixed_metrics)
            deltas.append(dict(cohort=cohort, metric=metric, baseline=lhs, old_m3=rhs, delta=rhs-lhs))
        gain = int(((before != truth) & (after == truth)).sum())
        loss = int(((before == truth) & (after != truth)).sum())
        assessments.append(dict(cohort=cohort, baseline_correct=int((before == truth).sum()),
                                final_correct=int((after == truth).sum()), repair=gain, harm=loss,
                                wrong_to_wrong=int((applied & (before != truth) & (after != truth)).sum()),
                                paired_exact_p=binomtest(gain, gain+loss).pvalue))
    return directions, ap_rows, assessments, deltas


if __name__ == '__main__':
    head = evaluate_head()
    direction, rankings, cohorts, metrics = evaluate_archived()
    for name, content in [('head_fit_and_holdout.csv', head), ('archived_directional_changes.csv', direction),
                          ('archived_class_AP_AUC.csv', rankings), ('archived_metric_delta.csv', metrics)]:
        write_csv(name, content)
    result = dict(record_level_only=True, historical_test_predictions_read=True,
                  raw_test_images_or_features_read=False, model_forward=False, fitting=False,
                  independent_confirmation=False, cohorts=cohorts, file_sha256=SOURCES)
    with (HERE / 'receipt.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(json.dumps(dict(head=head, directions=direction, cohorts=cohorts), indent=2))
