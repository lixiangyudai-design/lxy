"""Frozen Patch layout probe. Fits two identical binary readouts on 390 only."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'ei_m3_calibration97_pair_build_20261123'
GEOMETRY = HERE.parent/'ei_m3_margin_protected_revision_20261123'
METRICS = HERE.parent/'ei_current_three_module_factorial_batchfixed_20261116'
sys.path.insert(0,str(METRICS))
from single_label_metrics import CLASS_NAMES, evaluate

PCV,WET = 2,3


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def write(p,data):
    with p.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)


def arrays(p,digest):
    assert sha(p)==digest,p
    with np.load(p,allow_pickle=False) as npz:
        return {k:npz[k] for k in npz.files}


def csvdump(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def layout_features(maps,offsets):
    # Both arms summarize the same scalar patch responses with identical capacity.
    result = []
    for size in (4,8):
        d = 32//size
        blocks = maps.reshape(-1,d,size,d,size).mean((2,4))
        values = blocks.reshape(len(maps),-1)
        result.extend([
            values.std(1),
            np.quantile(values,.1,axis=1),
            np.quantile(values,.9,axis=1),
            np.abs(values).mean(1),
        ])
    features = np.stack(result,axis=1)
    return np.stack([features[a:b].mean(0) for a,b in zip(offsets[:-1],offsets[1:])])


def views(bag):
    original = bag['maps'].astype(np.float64)
    indices = np.random.default_rng(0).permutation(1024)
    randomized = original.reshape(-1,1024)[:,indices].reshape(original.shape)
    assert np.array_equal(np.sort(randomized.reshape(-1,1024),axis=1),np.sort(original.reshape(-1,1024),axis=1))
    expected = ['permuted_layout','true_layout']
    return dict(zip(expected,[layout_features(m,bag['offsets']) for m in (randomized,original)]))


def load_role(role,filename,n,export,backbone):
    source = export['exports'][role]
    bag = arrays(HERE/'server_results'/source['path'],source['sha256'])
    original = arrays(PRIOR/'server_results'/filename,backbone['exports'][filename])
    assert source['baseline_sha256']==backbone['exports'][filename]
    assert len(bag['ids'])==n==len(set(bag['ids']))
    assert all(np.array_equal(bag[k],original[k]) for k in ('ids','labels','counts'))
    assert bag['maps'].shape==(int(bag['offsets'][-1]),32,32)
    assert np.array_equal(np.diff(bag['offsets']),original['counts'])
    assert bag['offsets'][0]==0 and (bag['counts']>0).all()
    assert all(np.isfinite(bag[k]).all() for k in ('maps','slice_scores'))
    return bag,original


def eligible(z):
    return (z[:,PCV:WET+1].min(axis=1)>z[:,:PCV].max(axis=1))


def apply(z,delta):
    allowed = eligible(z)
    z_next = z.astype(np.float64).copy()
    raw = z_next[allowed]
    log_mass = np.logaddexp(raw[:,PCV],raw[:,WET])
    margin = raw[:,PCV]-raw[:,WET]+delta[allowed]
    proposed = np.stack((log_mass-np.logaddexp(0,-margin),log_mass-np.logaddexp(0,margin)),axis=1)
    z_next[allowed,PCV:WET+1] = proposed
    blocked = allowed & (z_next[:,PCV:].max(1)<=z_next[:,:PCV].max(1))
    z_next[blocked] = z[blocked]
    active = allowed & ~blocked
    assert np.array_equal(z_next[~active],z[~active])
    assert np.array_equal(z_next[:,:PCV],z[:,:PCV])
    assert np.array_equal(np.isin(z_next.argmax(1),[PCV,WET]),np.isin(z.argmax(1),[PCV,WET]))
    assert np.allclose(np.logaddexp(z_next[:,PCV],z_next[:,WET]),
                       np.logaddexp(z[:,PCV].astype(float),z[:,WET].astype(float)),atol=1e-12,rtol=0)
    return z_next,active,blocked


def main():
    started = time.monotonic()
    export = read(HERE/'server_results/export_complete.json')
    backbone = read(PRIOR/'server_results/backbone_completed.json')
    assert export['protocol_SHA256']==sha(HERE/'protocol.json')
    assert export['frozen_state_SHA256']==backbone['frozen_export_SHA256']
    assert export['state']=='COMPLETE' and not export['excluded_roles_read']
    support,fit = load_role('upstream_unique','fit390.npz',390,export,backbone)
    assert (fit['base'].argmax(1)==fit['labels']).all()
    use = eligible(fit['base']) & np.isin(fit['labels'],[PCV,WET])
    fit_y = (fit['labels'][use]==PCV).astype(int)
    assert set(fit_y)=={0,1}
    params = {}
    for condition,x in views(support).items():
        sc = StandardScaler().fit(x[use])
        reg = LogisticRegression(C=1.0,class_weight='balanced',random_state=0,solver='lbfgs',max_iter=1000)
        reg.fit(sc.transform(x[use]),fit_y)
        assert int(reg.n_iter_[0])<1000
        params[condition] = dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),
                                 coefficients=reg.coef_[0].tolist(),intercept=float(reg.intercept_[0]),
                                 iterations=int(reg.n_iter_[0]))
    write(HERE/'fit_sealed.json',dict(parameters=params,protocol_SHA256=sha(HERE/'protocol.json'),
          fit_records=390,fit_effective=dict(pcv=int(fit_y.sum()),wet=int((fit_y==0).sum())),
          fit_only=True,calibration_opened_after_fit=True))

    samples,calibration = load_role('calibration97','calibration97.npz',97,export,backbone)
    assert not set(fit['ids']) & set(calibration['ids'])
    with (GEOMETRY/'calibration_per_record.csv').open(encoding='utf-8-sig',newline='') as stream:
        bounds = list(csv.DictReader(stream))
    assert [r['record_id'] for r in bounds]==calibration['ids'].tolist()
    assert [r['true_class'] for r in bounds]==[CLASS_NAMES[y] for y in calibration['labels']]
    hard = np.array([r['baseline_correct']=='False' and r['true_class_reachable']=='False' for r in bounds])
    assert hard.sum()==16
    base = calibration['base']
    y = calibration['labels']
    outputs = dict(baseline=base)
    delta = {}
    active,blocked = {},{}
    for condition,x in views(samples).items():
        p = params[condition]
        delta[condition] = ((x-p['mean'])/p['scale'])@p['coefficients']+p['intercept']
        outputs[condition],active[condition],blocked[condition] = apply(base,delta[condition])
    old = base.argmax(1)
    rows,comparisons,all_metrics = [],[],{}
    base_ok = old==y
    for condition,z in outputs.items():
        pred = z.argmax(1)
        correct = pred==y
        ev = evaluate(z,y)['metrics']['softmax']
        members = [('ALL',np.ones(97,dtype=bool)),('ROUTE_INFEASIBLE',hard),
                   ('SINGLE_OCT',samples['counts']==1),('MULTI_OCT',samples['counts']>1)]
        members += [(k,y==i) for i,k in enumerate(CLASS_NAMES)]
        for label,mask in members:
            comparisons.append(dict(condition=condition,group=label,N=int(mask.sum()),
                correct=int((correct&mask).sum()),
                repaired=int((mask&~base_ok&correct).sum()),
                harmed=int((mask&base_ok&~correct).sum()),
                prediction_changes=int((mask&(pred!=old)).sum()),
                mAP=ev['mAP'] if label=='ALL' else '',mAUC=ev['mAUC'] if label=='ALL' else '',
                macro_F1=ev['F1'] if label=='ALL' else '',accuracy=ev['accuracy'] if label=='ALL' else ''))
        all_metrics[condition] = dict(**next(r for r in comparisons if r['condition']==condition and r['group']=='ALL'),
                                    hard_repairs=int((hard&correct).sum()),
                                    active=int(active[condition].sum()) if condition in active else 0,
                                    blocked=int(blocked[condition].sum()) if condition in blocked else 0)
    for i,rid in enumerate(calibration['ids']):
        row = dict(record_id=rid,true_class=CLASS_NAMES[y[i]],K=int(samples['counts'][i]),
                   eligible=bool(eligible(base)[i]),route_infeasible=bool(hard[i]))
        for name,z in outputs.items():
            prediction = int(z[i].argmax())
            row[name] = CLASS_NAMES[prediction]
            row[name+'_repair'] = int(not base_ok[i] and prediction==y[i])
            row[name+'_harm'] = int(base_ok[i] and prediction!=y[i])
            row.update({f'{name}_{cl}_logit':float(z[i,k]) for k,cl in enumerate(CLASS_NAMES)})
            if name!='baseline':
                row[name+'_binary_correction']=float(delta[name][i])
                row[name+'_active']=bool(active[name][i])
        rows.append(row)
    for candidate in ('permuted_layout','true_layout'):
        p = softmax(outputs[candidate],axis=1)[:,:PCV]
        assert np.allclose(p,softmax(base.astype(float),axis=1)[:,:PCV],atol=1e-12,rtol=0)
    csvdump(HERE/'calibration_metrics.csv',comparisons)
    csvdump(HERE/'calibration_per_record.csv',rows)
    with (HERE/'calibration_outputs.npz').open('xb') as stream:
        np.savez_compressed(stream,ids=calibration['ids'],labels=y,route_infeasible=hard,**outputs)
    orig = all_metrics['baseline']
    real = all_metrics['true_layout']
    control = all_metrics['permuted_layout']
    passes = real['hard_repairs']>0 and real['harmed']==0 and real['macro_F1']>=orig['macro_F1'] and real['mAP']>=orig['mAP']
    write(HERE/'outcome.json',dict(
          metrics=all_metrics, pcv_wet_eligible=int(eligible(base).sum()),
          hard_errors=16, hard_eligible=int((hard&eligible(base)).sum()), hard_outside_original_top2=int((hard&~eligible(base)).sum()),
          hard_single=int((hard&(samples['counts']==1)).sum()),
          protection_pass=passes, spatial_increment_pass=passes and real['hard_repairs']>control['hard_repairs'],
          calibration_is_independent=False, elapsed_seconds=time.monotonic()-started,
          hashes={f:sha(HERE/f) for f in ('fit_sealed.json','calibration_metrics.csv','calibration_per_record.csv','calibration_outputs.npz')}))
    print((HERE/'outcome.json').read_text(encoding='utf8'))


if __name__=='__main__':
    main()

