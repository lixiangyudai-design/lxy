"""A fixed spatial sensitivity screen on frozen OCT response maps."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
FILES = {
    'calibration97': ('ei_m3_spatial_evidence_matched_20261123/server_results',
        'calibration97_responses.npz','a83b178a5e7c99d6d107a0e429f7d638b70045cb99750c527c900f2c653ef33c',
        'b44729375d234641853eaf0e7c9f8f2b921d1c03fce8dd3a2de85ff6ff19b1e9'),
    'development122': ('ei_m3_flip_only_holdout122_20261123/server_results',
        'development122_responses.npz','166b2303b75263e72f44d95ccc950afde39764994f61f85d8a8f301f62002e34',
        '5fa2f0c9c7a5ce77b498f237d1f0cab1b4828a3200a8d223f27db6d68d668aaa'),
}
CLASSES = ('no_amd','dry_amd','pcv','wet_amd')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path, expected, sources):
    actual = sha(path)
    assert expected is None or actual == expected, path
    sources[str(path)] = actual
    return path


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))


def table(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def remaining(maps):
    tiles = sliding_window_view(maps, (8,8), axis=(-2,-1))
    total = maps.sum(axis=(-2,-1))
    maximum = tiles.sum(axis=(-2,-1)).max(axis=(-2,-1))
    # When there is no positive patch response, nothing supportive remains.
    return np.divide(total-maximum,total,out=np.zeros_like(total),where=total>0)


def cases_for(bag, rows, permutations):
    indexes = {rid:i for i,rid in enumerate(bag['ids'])}
    assert len(indexes) == len(bag['ids'])
    output = []
    for row in rows:
        i = indexes[row['record_id']]
        start,end = bag['offsets'][i:i+2]
        assert CLASSES[bag['labels'][i]] == row['truth'] and end-start == int(row['OCT_count'])
        target, incumbent = CLASSES.index(row['target']), CLASSES.index(row['initial'])
        assert {target,incumbent} == {2,3}
        scores = bag['slice_scores'][start:end].astype(np.float64)
        gaps = scores[:,target] - scores[:,incumbent]
        votes = scores.argmax(1) == target
        supporting = int(np.where(votes,gaps,-np.inf).argmax())
        assert votes.any() and float(row['strongest_margin']) == gaps[supporting]
        assert float(row['vote_share']) == votes.mean()
        signed = bag['maps'][start+supporting].astype(np.float64) * (1 if target==2 else -1)
        support = signed.clip(min=0.)
        shuffled = support.ravel()[permutations].reshape(-1,32,32)
        residual = float(remaining(support))
        negative_control = float(remaining(shuffled).mean())
        assert 0 <= residual <= 1 and 0 <= negative_control <= 1
        output.append(dict(role=row['role'], record_id=row['record_id'], truth=row['truth'],
                           initial=row['initial'], target=row['target'], outcome=row['outcome'],
                           old_proposed=row['old_proposed'], selected_slice_index=supporting,
                           strongest_slice_margin=float(gaps[supporting]), patch_mean=float(signed.mean()),
                           largest_window_removed_residual=residual, shuffled_residual=negative_control,
                           positive_mass=float(support.sum())))
    return output


def rank(rows, role):
    binary = [r for r in rows if r['outcome'] in ('repair','harm')]
    y = np.array([r['outcome']=='repair' for r in binary])
    p, n = int(y.sum()), int((~y).sum())
    metrics = []
    for field in ('strongest_slice_margin','patch_mean','shuffled_residual','largest_window_removed_residual'):
        z = np.array([r[field] for r in binary])
        pos,neg = z[y],z[~y]
        victories = int((pos[:,None] > neg[None,:]).sum())
        ties = int((pos[:,None] == neg[None,:]).sum())
        auc = float(roc_auc_score(y,z))
        assert abs(auc-(victories+.5*ties)/(p*n)) < 1e-12
        metrics.append(dict(role=role, feature=field, repairs=p, harms=n, AUC=auc,
                            AP=float(average_precision_score(y,z)), wins=victories, ties=ties))
    return metrics


def main():
    sources = {}
    path = REPRO/'module3_slice_signal_repair_20261130/candidate_evidence.csv'
    candidates = read_csv(pin(path,'2783de9acf9c55bf3b214e55f4268e65618385a86a71ae50e80a0ddd6591a17c',sources))
    assert len(candidates) == len({d['record_id'] for d in candidates}) == 15
    pin(HERE/'protocol.json',None,sources)
    pin(Path(__file__).resolve(),None,sources)
    rng = np.random.default_rng(20261130)
    permutations = np.stack([rng.permutation(1024) for _ in range(32)])
    # Check known extremes of the spatial intervention.
    concentrated = np.zeros((32,32)); concentrated[:8,:8] = 1
    assert float(remaining(concentrated)) == 0
    assert float(remaining(np.ones((32,32)))) == 0.9375
    all_cases, metrics, receipt, checkpoints = [], [], {}, []
    for role,(folder,filename,digest,report_digest) in FILES.items():
        root = REPRO/folder
        report = json.loads(pin(root/'export_complete.json',report_digest,sources).read_text(encoding='utf-8-sig'))
        assert report['exports'][role]['sha256'] == digest and report['grid'] == [32,32]
        checkpoints.append(tuple(report[k] for k in ('checkpoint_sha256','adapter_sha256','frozen_state_SHA256')))
        with np.load(pin(root/filename,digest,sources),allow_pickle=False) as f:
            bag = dict(f)
        assert np.array_equal(np.diff(bag['offsets']),bag['counts']) and np.isfinite(bag['maps']).all()
        assert bag['maps'].shape == (bag['offsets'][-1],32,32)
        rows = cases_for(bag,[c for c in candidates if c['role']==role],permutations)
        new = rank(rows,role)
        all_cases.extend(rows)
        metrics.extend(new)
        receipt[role] = new[3]['AUC'] > max(.5,new[0]['AUC'],new[2]['AUC'])
    assert checkpoints[0] == checkpoints[1]
    assert all(sha(Path(path)) == digest for path,digest in sources.items())
    table('case_spatial_response.csv',all_cases)
    table('reliability_comparison.csv',metrics)
    result = dict(passed=all(receipt.values()),cohorts=receipt,model_forward=False,parameter_updates=0,
                  deployment_rule_fitted=False,formal_test_read=False,source_SHA256=sources)
    with (HERE/'receipt.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(dict(gate=receipt,metrics=metrics)))


if __name__ == '__main__':
    main()
