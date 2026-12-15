"""Fit a residual against the existing fused margin and compare the full frozen path."""

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATCH = ROOT / 'module3_paired_upstream_seen_vs_unseen_20261201'
sys.path.insert(0, str(MATCH))
from compare import (BASE, CLASSES, LEGACY, PCV, WET, INPUTS, apply_head, binary_metrics, directional_counts,
                     features, final_metrics, load_role, pin, read_csv, reference, residual, sha, write_csv)


SOURCE = ROOT / 'module3_mirage_matched_readout_20261130/predictions.npz'
CONTROL = 'standalone_two_feature_head'
CANDIDATE = 'baseline_conditioned_residual'


def cached_scores(file, role):
    with np.load(file, allow_pickle=False) as archive:
        return {k: archive[f'{role}_{k}'] for k in ('ids','labels','historical_module2','historical_protected_M3','EI_OCT_linear')}


def read_inputs(group, bag, old_params):
    assert np.array_equal(bag['ids'], group['ids']) and np.array_equal(bag['labels'], group['labels'])
    patch = residual(features(bag), old_params)
    global_logits = group['EI_OCT_linear']
    result = np.column_stack((patch, global_logits[:, PCV] - global_logits[:, WET]))
    assert np.isfinite(result).all()
    return result


def eligible(logits):
    return logits[:, 2:].min(1) > logits[:, :2].max(1)


def fit(x, y, offset, scaler):
    design = np.column_stack((scaler.transform(x), np.ones(len(x))))
    weights = len(x)/(2*np.bincount(y.astype(int))[y.astype(int)])

    def objective(beta):
        logits = offset + design @ beta
        loss = np.dot(weights, np.logaddexp(0, logits) - y*logits) + 0.5*np.dot(beta[:2], beta[:2])
        grad = design.T @ (weights * (expit(logits)-y))
        grad[:2] += beta[:2]
        return loss, grad

    solved = minimize(objective, np.zeros(3), method='L-BFGS-B', jac=True,
                      options={'maxiter': 1000, 'ftol': 1e-13, 'gtol': 1e-8})
    assert solved.success and np.isfinite(solved.x).all()
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coefficients=solved.x[:2].tolist(),
                intercept=float(solved.x[2]), iterations=int(solved.nit), loss=float(solved.fun))


def trace(bag, baseline, commit, delta):
    from protected_writeback import guarded_writeback
    z, _, _ = reference.original.apply(baseline, delta)
    changed = z.argmax(1) != baseline.argmax(1)
    proposed = np.where(changed[:,None],z,baseline.astype(np.float64))
    _, confirmed = reference.confirm_oct_flip(baseline, proposed, bag['slice_scores'], bag['offsets'])
    final, applied = guarded_writeback(baseline,proposed,confirmed,commit)
    assert np.array_equal(final[~applied],baseline[~applied])
    assert np.array_equal(applied,final.argmax(1)!=baseline.argmax(1))
    return dict(proposal=proposed, confirmed=confirmed, applied=applied, final=final, delta=delta)


def save(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def write_json(name, content):
    with (HERE/name).open('x',encoding='utf-8') as handle:
        json.dump(content,handle,indent=2,ensure_ascii=False,allow_nan=False)


def main():
    started = time.monotonic()
    pin(HERE/'protocol.json')
    pin(Path(__file__))
    locked = reference.read(pin(MATCH/'receipt.json','496becbd0abd1e8c48c15ec14a4b867fb1d1881646b807b9fc0c5dba0ffe1cab'))
    for name, code in locked['source_SHA256'].items():
        if Path(name).suffix in ('.py','.json'):
            pin(ROOT/name,code)
    _, old_params = reference.verify_sources()
    export = reference.read(reference.PATCH/'server_results/export_complete.json')
    backbone = reference.read(reference.CAL/'backbone_completed.json')
    source = pin(SOURCE,'f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b')
    cal = cached_scores(source,'calibration_ids')
    bag97,z97 = load_role('calibration97',export,reference.PATCH/'server_results','calibration97.npz',backbone)
    assert len(cal['ids']) == 97
    fit_pair = np.isin(cal['labels'],[PCV,WET]) & eligible(cal['historical_module2'])
    target = cal['labels'][fit_pair]
    assert ((target==PCV).sum(),(target==WET).sum()) == (22,39)
    np.testing.assert_array_equal(cal['historical_module2'].argmax(1),z97['base'].argmax(1))
    x = read_inputs(cal,bag97,old_params)[fit_pair]
    base97 = cal['historical_module2'][fit_pair]
    margin97 = base97[:,PCV]-base97[:,WET]
    scaler = StandardScaler().fit(x)
    params = {CONTROL:fit(x,target==PCV,np.zeros(len(x)),scaler),
              CANDIDATE:fit(x,target==PCV,margin97,scaler)}
    fit_ids = cal['ids'][fit_pair].tolist()
    save('fit_roster.csv',[dict(record_id=rid,label=CLASSES[label]) for rid,label in zip(fit_ids,target)])
    write_json('fit_sealed.json',dict(fit_records=61,fit_roster_sha256=sha(HERE/'fit_roster.csv'),
                                     params=params,fitted_before_opening_holdout_scores=True))

    held = cached_scores(source,'development_ids')
    hold = reference.read(reference.HOLD/'server_results/export_complete.json')
    assert all(hold[key]==export[key] for key in ('frozen_state_SHA256','checkpoint_sha256','adapter_sha256'))
    bag,_ = load_role('development122',hold,reference.HOLD/'server_results')
    assert len(held['ids'])==122 and set(cal['ids']).isdisjoint(held['ids'])
    source_rows = read_csv(pin(MATCH/'per_record.csv','d7699b34d3958d35be60d3a90ecf14c27b5bda7085ea0caffbfd71db16f6c613'))
    assert held['ids'].tolist()==[r['record_id'] for r in source_rows]
    truth=held['labels']
    assert [CLASSES[i] for i in truth]==[r['truth'] for r in source_rows]
    base,old = held['historical_module2'],held['historical_protected_M3']
    for prefix, values in [(BASE,base),(LEGACY,old)]:
        np.testing.assert_array_equal(values,[[float(r[f'{prefix}_{c}_logit']) for c in CLASSES] for r in source_rows])
    commit=np.array([r['m2_committed']=='True' for r in source_rows])
    assert int(commit.sum())==3
    new_x=read_inputs(held,bag,old_params)
    runs={arm:trace(bag,base,commit,residual(new_x,head)) for arm,head in params.items()}
    old_run=apply_head(bag,base,commit,old_params)
    np.testing.assert_array_equal(old_run['final'],old)
    arms={BASE:base,LEGACY:old,**{arm:r['final'] for arm,r in runs.items()}}
    metrics=[final_metrics(arm,base,logits,truth,old) for arm,logits in arms.items()]
    directional=[row for arm,data in {LEGACY:old_run,**runs}.items() for row in directional_counts(arm,base.argmax(1),data,truth)]
    binary=[]
    margin=base[:,PCV]-base[:,WET]
    held_pair=eligible(base)&np.isin(truth,[PCV,WET])
    for arm,head in params.items():
        offset=margin97 if arm==CANDIDATE else np.zeros(len(x))
        binary.append(binary_metrics(arm,'objective_fit_score',target,residual(x,head)+offset))
        binary.append(binary_metrics(arm,'held_actual_paired_margin',truth[held_pair],(margin+runs[arm]['delta'])[held_pair]))
    details=[]
    for i,rid in enumerate(held['ids']):
        row=dict(record_id=str(rid),truth=CLASSES[truth[i]],baseline=CLASSES[base[i].argmax()],
                 m2_committed=bool(commit[i]),patch_signal=float(new_x[i,0]),global_oct_signal=float(new_x[i,1]))
        for name,values in arms.items():
            row[f'{name}_pred']=CLASSES[values[i].argmax()]
            row.update({f'{name}_{c}_logit':float(values[i,j]) for j,c in enumerate(CLASSES)})
        for name,run in runs.items():
            proposal=run['proposal'][i].argmax()
            row.update({f'{name}_residual':float(run['delta'][i]),f'{name}_proposal':CLASSES[proposal] if proposal!=base[i].argmax() else '',
                        f'{name}_confirmed':bool(run['confirmed'][i]),f'{name}_applied':bool(run['applied'][i])})
        details.append(row)
    for name,rows in [('metrics.csv',metrics),('directional.csv',directional),('binary_scores.csv',binary),('per_record.csv',details)]:
        save(name,rows)
    write_json('receipt.json',dict(head_fits=2,fit_records=61,holdout_records=122,old_chain_only=True,source_sha256=INPUTS,
                                  fitting_evaluation_record_overlap=0,official_test_access=False,image_forward=False,
                                  test_tuning=False,seconds=time.monotonic()-started))
    print(json.dumps(dict(metrics=metrics,directional=directional,binary=binary,params=params),indent=2))


if __name__=='__main__':
    main()
