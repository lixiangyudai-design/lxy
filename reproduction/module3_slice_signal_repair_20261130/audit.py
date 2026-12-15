"""Offline reliability screen for the original protected Module 3."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
OLD = REPRO/'module3_writeback_margin_validation_20261130'/'verify.py'


def load_archived():
    spec = importlib.util.spec_from_file_location('archived_writeback', OLD)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.pin(OLD)
    previous.pin(Path(__file__).resolve())
    previous.pin(HERE/'protocol.json')
    previous.HERE = HERE
    a = previous.archived
    proof = a.read(previous.pin(previous.PROTECT/'protection_receipt.json',
        'a8cb14a5be12ab37d6c37e5059b074db2487d3afa30478b42bfd8c42616435aa'))
    previous.pin(previous.PROTECT/'protected_writeback.py', proof['rule_sha256'])
    prior = {(r['role'], r['condition']):r for r in previous.read_rows(previous.pin(previous.PROTECT/'metrics.csv',
        'fad2a098cfd9ec42dcaffd898b8c5df0eb5db0fdf343859116b278606cc2c09d'))}
    plan = a.read(previous.pin(a.M2/'locked_protocol.json',
        'a55b448a0f05ae43292d10d319d4a6e3c6db4269b714f4711b8ccc9f18f2a901'))
    previous.pin(a.M2/'scores_readout.py', plan['readout_sha256'])
    anchor, params = a.verify_sources()
    split = a.read(previous.pin(a.LOCK, anchor['split_sha256']))
    for key, name in [('feature_code_sha256', 'fit.py'), ('fit_sealed_sha256', 'fit_sealed.json')]:
        previous.pin(a.PATCH/name, anchor[key])
    guard = a.Module2ScoreReadout(previous.pin(a.M2/'fixed_heads.json', plan['fixed_head_sha256'])).eval()
    setup = dict(plan=plan, anchor=anchor, par=params, guard=guard, split=split, prior=prior,
                 expected_hashes=proof['inputs_sha256'])
    return previous, a, split, setup


def evidence(previous, a, data, role):
    calibration = role == 'calibration97'
    folder = (a.PATCH if calibration else a.HOLD)/'server_results'
    export = a.read(folder/'export_complete.json')['exports'][role]
    bag = a.checked(folder/export['path'], export['sha256'])
    source = a.checked(a.CAL/'calibration97.npz', export['baseline_sha256']) if calibration else bag
    incumbent, labels = data['source'], data['y']
    committed = incumbent != source['base'].argmax(1)
    assert all(np.array_equal(bag[k], source[k]) for k in ('ids','labels','counts'))
    assert not np.any(committed & data['accepted'])
    rows = []
    for i, (lo, hi) in enumerate(zip(bag['offsets'][:-1], bag['offsets'][1:])):
        initial = int(incumbent[i])
        if committed[i] or initial not in (2, 3) or hi-lo < 2:
            continue
        target = 5 - initial
        view = bag['slice_scores'][lo:hi]
        vote = view.argmax(1) == target
        if not vote.any():
            continue
        gaps = view[:, target].astype(np.float64) - view[:, initial].astype(np.float64)
        winner = np.where(vote, gaps, -np.inf).argmax()
        outcome = 'repair' if labels[i] == target else 'harm' if labels[i] == initial else 'wrong_to_wrong'
        rows.append(dict(role=role, record_id=bag['ids'][i], truth=previous.NAMES[labels[i]],
                         initial=previous.NAMES[initial], target=previous.NAMES[target], OCT_count=int(hi-lo),
                         outcome=outcome, old_proposed=bool(data['target'][i] == target),
                         old_writeback=bool(data['accepted'][i] and data['target'][i] == target),
                         strongest_margin=float(gaps[winner]), vote_share=float(vote.mean()),
                         other_slice_margin=float(np.median(np.delete(gaps, winner))),
                         all_slice_margins='|'.join(f'{v:.10g}' for v in gaps)))
    return rows


def ranking(rows, role):
    binary = [r for r in rows if r['outcome'] in ('repair','harm')]
    labels = np.array([r['outcome'] == 'repair' for r in binary])
    p, n = int(labels.sum()), int((~labels).sum())
    result = []
    for name in ('strongest_margin','vote_share','other_slice_margin'):
        z = np.array([r[name] for r in binary])
        result.append(dict(role=role, feature=name, repairs=p, harms=n,
                           wrong_to_wrong=len(rows)-len(binary),
                           AUC=float(roc_auc_score(labels,z)) if p and n else None,
                           AP=float(average_precision_score(labels,z)) if p and n else None,
                           repair_gt_harm=int((z[labels,None] > z[~labels][None,:]).sum()),
                           repair_eq_harm=int((z[labels,None] == z[~labels][None,:]).sum())))
    return result


def tally(rows, data, role, previous):
    results = []
    selections = [('all_slice_candidates',rows),('also_proposed_by_old',[r for r in rows if r['old_proposed']]),
                  ('accepted_by_old',[r for r in rows if r['old_writeback']]),
                  ('not_proposed_by_old',[r for r in rows if not r['old_proposed']])]
    for name, subset in selections:
        for direction in ('all','pcv','wet_amd'):
            chosen = subset if direction == 'all' else [r for r in subset if r['target'] == direction]
            results.append(dict(role=role, subset=name, target=direction, N=len(chosen),
                                **{outcome:sum(r['outcome']==outcome for r in chosen)
                                    for outcome in ('repair','harm','wrong_to_wrong')}))
    stats = []
    for name, scores in [('module2',data['base']),('old_protected_module3',data['old'])]:
        m = previous.archived.original.evaluate(scores,data['y'])['metrics']['softmax']
        stats.append(dict(role=role, variant=name, N=len(data['y']),
                          **previous.archived.summary(data['y'],data['source'],scores.argmax(1)),
                          **{k:m[v] for k,v in previous.METRIC_KEYS.items()}))
    return results, stats


def main():
    previous, a, split, setup = load_archived()
    all_rows, summaries, metric_rows, ranks = [], [], [], []
    rosters, support = [], {}
    for role in ('calibration97','development122'):
        data = previous.historical_input(role, **setup)
        assert not set(data['ids']) & set(split['upstream_ids'])
        rosters.append(set(data['ids']))
        rows = evidence(previous,a,data,role)
        all_rows.extend(rows)
        counts, metrics = tally(rows,data,role,previous)
        summaries.extend(counts)
        metric_rows.extend(metrics)
        features = ranking(rows,role)
        ranks.extend(features)
        new = features[-1]
        support[role] = bool(min(new['repairs'],new['harms']) >= 2 and new['AUC'] > 0.5 and
                             new['AUC'] > max(x['AUC'] for x in features[:-1]))
    assert rosters[0].isdisjoint(rosters[1])
    previous.write('candidate_evidence.csv',all_rows)
    previous.write('coverage.csv',summaries)
    previous.write('old_m3_metrics.csv',metric_rows)
    previous.write('reliability_ranking.csv',ranks)
    for path,digest in previous.PINS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    previous.save('receipt.json',dict(fit_released=all(support.values()),evidence_gate=support,training_updates=0,
                                      model_forward=False,test_read=False,development79_read=False,
                                      source_SHA256={str(p):d for p,d in previous.PINS.items()}))
    print(json.dumps(dict(gate=support, rankings=ranks, baseline=metric_rows)))


if __name__ == '__main__':
    main()
