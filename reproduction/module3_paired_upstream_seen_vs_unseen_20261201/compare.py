"""Fit two capacity- and class-matched Patch heads and compare on the same frozen holdout."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTECT = ROOT / 'module3_preserve_module2_commits_20261129'
UPSTREAM = ROOT / 'module3_incremental_on_revised_module2_20261129'
sys.path[:0] = [str(UPSTREAM), str(PROTECT)]
import audit_incremental_module3 as reference
from protected_writeback import guarded_writeback

CLASSES = tuple(reference.CLASSES)
PCV, WET = 2, 3
BASE, LEGACY, SEEN, UNSEEN = ('baseline_M12', 'original_M3_fit255', 'seen_fit61', 'unseen_fit61')
INPUTS = {}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(path, expected=None):
    actual = sha(path)
    assert expected is None or actual == expected, path
    INPUTS[str(path.relative_to(ROOT))] = actual
    return path


def write_csv(name, rows):
    with (HERE / name).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, content):
    with (HERE / name).open('x', encoding='utf-8') as stream:
        json.dump(content, stream, indent=2, ensure_ascii=False, allow_nan=False)


def load_role(group, ref, source, original_file=None, original_ref=None):
    entry = ref['exports'][group]
    path = source / entry['path']
    pin(path, entry['sha256'])
    if original_file is None:
        bag = original = reference.checked(path, entry['sha256'])
    else:
        pin(reference.CAL / original_file, entry['baseline_sha256'])
        bag, original = reference.original.load_role(group, original_file, entry['records'], ref, original_ref)
    assert np.array_equal(np.diff(bag['offsets']), original['counts'])
    assert bag['offsets'][0] == 0 and bag['offsets'][-1] == len(bag['maps']) == len(bag['slice_scores'])
    assert all(np.array_equal(bag[key], original[key]) for key in ('ids', 'labels', 'counts'))
    return bag, original


def eligible_for_fit(data):
    return reference.original.eligible(data['base']) & np.isin(data['labels'], (PCV, WET))


def features(bag):
    return reference.original.views(bag)['permuted_layout']


def residual(x, params):
    return ((x - params['mean']) / params['scale']) @ params['coefficients'] + params['intercept']


def binary_metrics(arm, role, truth, score):
    binary = truth == PCV
    assert int(binary.sum()) and int((~binary).sum())
    return dict(arm=arm, role=role, n=len(truth), pcv=int(binary.sum()), wet=int((~binary).sum()),
                AUC=roc_auc_score(binary, score), balanced_accuracy=balanced_accuracy_score(binary, score > 0),
                predicted_PCV=int((score > 0).sum()))


def fit_head(arm, bag, indices):
    x = features(bag)[indices]
    truth = bag['labels'][indices]
    assert x.shape == (61, 8) and int((truth == PCV).sum()) == 22 and int((truth == WET).sum()) == 39
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, class_weight='balanced', random_state=0, solver='lbfgs', max_iter=1000)
    model.fit(scaler.transform(x), truth == PCV)
    assert model.n_iter_[0] < 1000
    params = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coefficients=model.coef_[0].tolist(),
                  intercept=float(model.intercept_[0]), iterations=int(model.n_iter_[0]))
    fit = binary_metrics(arm, 'fit', truth, residual(x, params))
    members = [dict(arm=arm, record_id=str(bag['ids'][i]), label=CLASSES[bag['labels'][i]]) for i in indices]
    return params, fit, members


def apply_head(bag, baseline, commit, params):
    proposal, _, accepted, score = reference.m3(bag, baseline, params)
    final, applied = guarded_writeback(baseline, proposal, accepted, commit)
    assert np.array_equal(final[~applied], baseline[~applied])
    assert np.array_equal(applied, final.argmax(1) != baseline.argmax(1))
    return dict(proposal=proposal, confirmed=accepted, final=final, applied=applied, delta=score)


def final_metrics(arm, base, logits, truth, old):
    m = reference.original.evaluate(logits, truth)['metrics']['softmax']
    stats = reference.summary(truth, base.argmax(1), logits.argmax(1))
    vs_old = reference.summary(truth, old.argmax(1), logits.argmax(1))
    cm = m['confusion_matrix']
    return dict(arm=arm, n=len(truth), **stats, gains_vs_legacy=vs_old['corrected'], harms_vs_legacy=vs_old['harmed'],
                Accuracy=m['accuracy'], Macro_Precision=m['Precision'], Macro_Recall=m['Recall'], Macro_F1=m['F1'],
                mAP=m['mAP'], mAUC=m['mAUC'], mS2=m['mS2'], PCV_to_wet=int(cm[PCV][WET]), wet_to_PCV=int(cm[WET][PCV]))


def directional_counts(arm, base_pred, run, truth):
    candidates, final = run['proposal'].argmax(1), run['final'].argmax(1)
    rows = []
    for initial, target in ((PCV, WET), (WET, PCV)):
        start = base_pred == initial
        proposed = start & (candidates == target)
        applied = start & (final == target)
        rows.append(dict(arm=arm, initial=CLASSES[initial], target=CLASSES[target],
                         opportunities=int((start & (truth == target)).sum()), proposed=int(proposed.sum()),
                         proposal_repairs=int((proposed & (truth == target)).sum()),
                         proposal_harms=int((proposed & (truth == initial)).sum()),
                         confirmed=int((proposed & run['confirmed']).sum()), applied=int(applied.sum()),
                         repairs=int((applied & (truth == target)).sum()), harms=int((applied & (truth == initial)).sum())))
    return rows


def main():
    started = time.monotonic()
    protocol = pin(HERE / 'protocol.json')
    pin(Path(__file__))
    protected = reference.read(pin(PROTECT / 'protection_receipt.json'))
    pin(PROTECT / 'protected_writeback.py', protected['rule_sha256'])
    pin(UPSTREAM / 'audit.json', protected['source_audit_sha256'])
    ancestors, legacy = reference.verify_sources()
    pin(reference.PATCH / 'fit.py', ancestors['feature_code_sha256'])
    pin(reference.PATCH / 'fit_sealed.json', ancestors['fit_sealed_sha256'])
    split = reference.read(pin(reference.LOCK, ancestors['split_sha256']))
    plan = reference.read(pin(reference.M2 / 'locked_protocol.json'))
    assert ancestors['ei_checkpoint_sha256'] == plan['checkpoint_sha256']
    assert ancestors['adapter_checkpoint_sha256'] == plan['adapter_sha256']
    assert ancestors['frozen_model_state_sha256'] == plan['frozen_state_sha256']
    pin(reference.M2 / 'scores_readout.py', plan['readout_sha256'])
    guard = reference.Module2ScoreReadout(pin(reference.M2 / 'fixed_heads.json', plan['fixed_head_sha256'])).eval()
    export = reference.read(pin(reference.PATCH / 'server_results/export_complete.json'))
    backbone = reference.read(pin(reference.CAL / 'backbone_completed.json'))
    assert export['frozen_state_SHA256'] == ancestors['frozen_model_state_sha256']
    assert export['checkpoint_sha256'] == ancestors['ei_checkpoint_sha256'] and export['adapter_sha256'] == ancestors['adapter_checkpoint_sha256']
    upstream, upstream_z = load_role('upstream_unique', export, reference.PATCH / 'server_results', 'fit390.npz', backbone)
    calibration, calibration_z = load_role('calibration97', export, reference.PATCH / 'server_results', 'calibration97.npz', backbone)
    assert upstream['ids'].tolist() == split['upstream_ids'] and len(upstream['ids']) == 390
    assert calibration['ids'].tolist() == split['calibration_ids'] and len(calibration['ids']) == 97
    assert set(upstream['ids']).isdisjoint(calibration['ids'])
    insample, outsider = eligible_for_fit(upstream_z), eligible_for_fit(calibration_z)
    assert (insample.sum(), outsider.sum()) == (255, 61)
    rng = np.random.default_rng(0)
    in_fit = np.sort(np.concatenate([rng.choice(np.flatnonzero(insample & (upstream['labels'] == label)), size=count, replace=False)
                                    for label, count in ((PCV, 22), (WET, 39))]))
    out_fit = np.flatnonzero(outsider)
    params_a, fit_a, members_a = fit_head(SEEN, upstream, in_fit)
    params_b, fit_b, members_b = fit_head(UNSEEN, calibration, out_fit)
    fit_members = members_a + members_b
    write_csv('fit_roster.csv', fit_members)
    write_json('fit_sealed.json', dict(arms={SEEN: params_a, UNSEEN: params_b}, fitted_before_opening_122=True,
                                      training_members_sha256=sha(HERE / 'fit_roster.csv'), protocol_sha256=sha(protocol)))

    hold_ref = reference.read(pin(reference.HOLD / 'server_results/export_complete.json'))
    assert all(hold_ref[key] == export[key] for key in ('frozen_state_SHA256', 'checkpoint_sha256', 'adapter_sha256'))
    bag, held = load_role('development122', hold_ref, reference.HOLD / 'server_results')
    assert bag['ids'].tolist() == split['development_ids'] and len(set(bag['ids'])) == 122
    assert set(bag['ids']).isdisjoint(upstream['ids']) and set(bag['ids']).isdisjoint(calibration['ids'])
    truth = held['labels']
    with torch.inference_mode():
        t = torch.from_numpy
        slices = [t(bag['slice_scores'][a:b]) for a,b in zip(bag['offsets'][:-1],bag['offsets'][1:])]
        scores, trace = guard.from_corrected(t(held['f']), t(held['o']), slices, t(held['g']), diagnostics=True)
    baseline, commit = scores.numpy(), trace['committed'].numpy()
    np.testing.assert_array_equal(trace['original'].numpy(), held['base'])
    assert int(commit.sum()) == protected['cohorts']['development122']['m2_committed'] == 3
    runs = {arm: apply_head(bag, baseline, commit, params) for arm, params in ((LEGACY, legacy), (SEEN, params_a), (UNSEEN, params_b))}
    run_old = runs[LEGACY]['final']
    baseline_p = baseline.argmax(1)
    metric_table = [final_metrics(BASE, baseline, baseline, truth, run_old)]
    metric_table.extend(final_metrics(arm, baseline, data['final'], truth, run_old) for arm, data in runs.items())
    prior_metrics = read_csv(pin(PROTECT / 'metrics.csv'))
    for index, role in [(0, 'new_M2'), (1, 'M3_preserve_M2_commits')]:
        known = next(r for r in prior_metrics if (r['role'],r['condition']) == ('development122',role))
        now = metric_table[index]
        assert all(float(known[k]) == now[k] for k in ('correct','corrected','harmed','mAP','mAUC'))
        assert float(known['macro_F1']) == now['Macro_F1']
    eligible_held = eligible_for_fit(held)
    assert int(eligible_held.sum()) == 78
    binary = [fit_a, fit_b]
    gate = np.isin(truth, [PCV, WET])
    for arm, data in runs.items():
        for label, mask in [('holdout122_fit_eligible', eligible_held), ('holdout122_all_pair', gate)]:
            binary.append(binary_metrics(arm, label, truth[mask], data['delta'][mask]))
    direction = [row for arm, run in runs.items() for row in directional_counts(arm, baseline_p, run, truth)]
    cases = []
    for i, rid in enumerate(bag['ids']):
        record = dict(record_id=str(rid), truth=CLASSES[truth[i]], m2_committed=bool(commit[i]), baseline_pred=CLASSES[baseline_p[i]])
        for arm, run in runs.items():
            candidate, final = int(run['proposal'][i].argmax()), int(run['final'][i].argmax())
            record.update({f'{arm}_candidate': CLASSES[candidate] if candidate != baseline_p[i] else '',
                           f'{arm}_confirmed': bool(run['confirmed'][i]), f'{arm}_applied': bool(run['applied'][i]),
                           f'{arm}_pred': CLASSES[final], f'{arm}_residual': float(run['delta'][i])})
        for arm, arr in [(BASE, baseline), *((k,r['final']) for k,r in runs.items())]:
            record.update({f'{arm}_{label}_logit': float(arr[i,k]) for k,label in enumerate(CLASSES)})
        cases.append(record)
    write_csv('final_metrics.csv', metric_table)
    write_csv('head_scores.csv', binary)
    write_csv('directional.csv', direction)
    write_csv('per_record.csv', cases)
    write_json('receipt.json', dict(fixed_upstream=True, head_fits=2, train_size=61, fit_rosters_disjoint=True,
                                     evaluation_fit_record_overlap=0, archival_baseline_and_M3_verified=True,
                                     official_test_access=False, model_forward=False, patient_independence='UNKNOWN',
                                     source_SHA256=INPUTS, seconds=time.monotonic()-started))
    print(json.dumps(dict(metrics=metric_table, head=binary, directions=direction), indent=2))


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


if __name__ == '__main__':
    main()
