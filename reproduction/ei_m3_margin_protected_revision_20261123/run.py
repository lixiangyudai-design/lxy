import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'ei_m3_calibration97_pair_build_20261123'
OLD = HERE.parent/'ei_current_three_module_factorial_batchfixed_20261116'
sys.path.insert(0,str(OLD))
from interval_helpers import weight_interval
from single_label_metrics import CLASS_NAMES, evaluate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path,obj):
    with path.open('x',encoding='utf8') as out:
        json.dump(obj,out,indent=2,ensure_ascii=False,allow_nan=False)


def npz(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_role(path,digest,n,counts):
    assert sha(path)==digest
    d = npz(path)
    assert len(d['ids'])==len(set(d['ids']))==n
    assert np.bincount(d['labels'],minlength=4).tolist()==counts
    assert all(d[k].dtype==np.float32 for k in ('f','o','g','cf','oc','base'))
    assert all(np.isfinite(d[k]).all() for k in ('f','o','g','cf','oc','base'))
    assert (d['g']>0).all()
    assert np.array_equal((np.stack((d['f'],d['o']),1)*d['g'][:,:,None]).sum(1),d['base'])
    return d


def context(d,s):
    f,o,g = d['f'],d['o'],d['g']
    scores = np.concatenate((f-f.mean(1,keepdims=True),o-o.mean(1,keepdims=True),g),1).astype(float)
    cls = np.concatenate((d['cf'],d['oc']),1).astype(float)
    view = ((scores@s['rs']-s['sm'])/s['ss']+(cls@s['rh']-s['hm'])/s['hs']-s['cm'])/s['cs']
    return view.astype(np.float32).astype(float)


def contrasts(d):
    y = d['labels']
    indices = np.arange(len(y))
    rival = np.array([np.flatnonzero(np.arange(4)!=c) for c in y])
    def branch(k):
        z = d[k].astype(float)
        return z[indices,y,None]-z[indices[:,None],rival]
    return branch('f'),branch('o')


def original_weight(d):
    g = d['g'].astype(float)
    return g[:,0]/g.sum(1)


def logits(d,x,coef):
    raw = original_weight(d)+x@coef
    w = np.clip(raw,0,1)
    mass = d['g'].astype(float).sum(1)
    route = (np.stack((w,1-w),1)*mass[:,None]).astype(np.float32)
    unchanged = (x@coef)==0
    route[unchanged] = d['g'][unchanged]
    z = (np.stack((d['f'],d['o']),1)*route[:,:,None]).sum(1)
    assert np.array_equal(z[unchanged],d['base'][unchanged])
    return z,w,int(((raw<0)|(raw>1)).sum())


def fit(d,x):
    n,p = x.shape
    f,o = contrasts(d)
    delta = f-o
    w = original_weight(d)
    margin_at_zero = o+delta*w[:,None]
    min_base = margin_at_zero.min(1)
    # For each record constrain the auxiliary margin by all three class rivals.
    margin_column = csr_matrix((np.ones(3*n),(np.arange(3*n),np.repeat(np.arange(n),3))),shape=(3*n,n))
    a = hstack((csr_matrix((-delta[:,:,None]*x[:,None,:]).reshape(3*n,p)),margin_column))
    # Original blend plus the correction must remain a convex combination on fit records.
    route_limits = vstack((csr_matrix(x),csr_matrix(-x)))
    zeros = csr_matrix((2*n,n))
    constraints = vstack((a,hstack((route_limits,zeros)))).tocsr()
    rhs = np.concatenate((margin_at_zero.ravel(),1-w,w))
    counts = np.bincount(d['labels'],minlength=4)
    case_weight = 1/(4*counts[d['labels']])
    objective = np.r_[np.zeros(p),-case_weight]
    result = linprog(objective,A_ub=constraints,b_ub=rhs,
                     bounds=[(None,None)]*p+[(float(v),None) for v in min_base],
                     method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert result.success,result.message
    coef = result.x[:p]
    raw_weight = w+x@coef
    assert min(raw_weight)>=-1e-8 and max(raw_weight)<=1+1e-8
    model_margin = (o+delta*np.clip(raw_weight,0,1)[:,None]).min(1)
    assert (model_margin-min_base).min()>=-1e-7
    predicted,written,clipped = logits(d,x,coef)
    assert np.array_equal(predicted.argmax(1),d['base'].argmax(1))
    return coef,dict(fit_macro_margin_baseline=float(case_weight@min_base),
                    fit_macro_margin_candidate=float(case_weight@model_margin),
                    fit_minimum_gain=float((model_margin-min_base).min()),
                    fit_margin_increased=int(((model_margin-min_base)>1e-7).sum()),
                    fit_correct=int((predicted.argmax(1)==d['labels']).sum()),
                    fit_maximum_CFP_weight_change=float(np.max(np.abs(written-w))),
                    numerically_clipped_fit_records=clipped)


def explain(d,outputs):
    y = d['labels']
    b = d['base'].argmax(1)
    f,o = d['f'].argmax(1),d['o'].argmax(1)
    g = original_weight(d)
    rows = []
    for i in range(len(y)):
        target = int(y[i])
        low,high,lc,hc,valid = weight_interval(d['f'][i],d['o'][i],target)
        distance = max(0,float(low)-g[i],g[i]-float(high)) if valid else None
        rows.append(dict(record_id=str(d['ids'][i]),true_class=CLASS_NAMES[target],baseline=CLASS_NAMES[b[i]],
                         CFP=CLASS_NAMES[f[i]],OCT=CLASS_NAMES[o[i]],CFP_weight=float(g[i]),
                         baseline_correct=bool(target==b[i]),true_class_reachable=bool(valid),
                         feasible_CFP_lower=str(low) if valid else '',feasible_CFP_upper=str(high) if valid else '',
                         lower_closed=bool(lc) if valid else '',upper_closed=bool(hc) if valid else '',
                         CFP_weight_change_infimum=distance,
                         **{key:CLASS_NAMES[z[i].argmax()] for key,z in outputs.items() if key!='baseline'}))
    return rows


def main():
    start = time.monotonic()
    protocol = read(HERE/'protocol.json')
    completion = read(PRIOR/'server_results/backbone_completed.json')
    previous = read(PRIOR/'candidate_fit_receipt.json')
    scalers = PRIOR/'candidate/fit_scaling.npz'
    assert sha(scalers)==previous['frozen_files_SHA256']['fit_scaling.npz']
    assert all(not completion[key] for key in ('selector_trained','excluded_subsets_evaluated'))
    d = load_role(PRIOR/'server_results/fit390.npz',completion['exports']['fit390.npz'],390,[99,12,92,187])
    assert sha(PRIOR/'server_results/fit390.npz')==previous['fit_source_sha256']
    assert np.array_equal(d['base'].argmax(1),d['labels'])
    s = npz(scalers)
    fit_views = dict(global_shift=np.ones((390,1)),case_shift=np.column_stack((context(d,s),np.ones(390))))
    learned = {}
    records = {}
    locked_inputs = dict(protocol_SHA256=sha(HERE/'protocol.json'),source_fit_SHA256=previous['fit_source_sha256'],
                         source_scale_SHA256=sha(scalers),official_roles=protocol['scope'])
    fit_receipt = HERE/'fit_sealed.json'
    if fit_receipt.exists():
        receipt = read(fit_receipt)
        assert all(receipt[k]==v for k,v in locked_inputs.items())
        learned = {name:np.asarray(receipt['conditions'][name]['coefficients']) for name in fit_views}
    else:
        for name,x in fit_views.items():
            coef,record = fit(d,x)
            learned[name] = coef
            records[name] = dict(coefficients=coef.tolist(), **record)
        save(fit_receipt,dict(**locked_inputs,conditions=records))
    c = load_role(PRIOR/'server_results/calibration97.npz',completion['exports']['calibration97.npz'],97,[25,3,22,47])
    assert not set(d['ids']) & set(c['ids'])
    cv = dict(global_shift=np.ones((97,1)),case_shift=np.column_stack((context(c,s),np.ones(97))))
    outputs = {'baseline':c['base']}
    weights = {'baseline':original_weight(c)}
    clipped = {}
    for name,x in cv.items():
        outputs[name],weights[name],clipped[name] = logits(c,x,learned[name])
    assert np.array_equal(logits(c,cv['case_shift'],np.zeros(9))[0],c['base'])
    reachability = explain(c,outputs)
    y = c['labels']
    b = c['base'].argmax(1)
    metrics = []
    for name,z in outputs.items():
        for label,mask in [('ALL',np.ones(97,dtype=bool))]+[(k,y==i) for i,k in enumerate(CLASS_NAMES)]:
            yp = z.argmax(1)
            count = int(mask.sum())
            corr = int((mask&(yp==y)).sum())
            m = dict(run=name,class_name=label,n=count,correct=corr,
                     repaired=int((mask&(b!=y)&(yp==y)).sum()),harmed=int((mask&(b==y)&(yp!=y)).sum()),
                     score_mAP='',score_mAUC='',macro_F1='',macro_Recall='',accuracy='')
            if label=='ALL':
                ev = evaluate(z,y)['metrics']['softmax']
                m.update(score_mAP=ev['mAP'],score_mAUC=ev['mAUC'],macro_F1=ev['F1'],macro_Recall=ev['Recall'],accuracy=ev['accuracy'])
            metrics.append(m)
    for i,row in enumerate(reachability):
        for key,z in outputs.items():
            row[key+'_CFP_weight'] = float(weights[key][i])
            row.update({f'{key}_{k}_logit':float(z[i,j]) for j,k in enumerate(CLASS_NAMES)})
    table(HERE/'calibration_per_record.csv',reachability)
    table(HERE/'calibration_metrics.csv',metrics)
    wrong = [r for r in reachability if not r['baseline_correct']]
    if len(wrong)!=20:
        raise ValueError('Locked baseline check failed')
    possible = [r for r in wrong if r['true_class_reachable']]
    overall = {r['run']:r for r in metrics if r['class_name']=='ALL'}
    base,case = (overall[k] for k in ('baseline','case_shift'))
    passed = case['repaired']>0 and case['harmed']==0 and case['macro_F1']>=base['macro_F1'] and case['score_mAP']>=base['score_mAP']
    save(HERE/'outcome.json',dict(calibration_SHA256=completion['exports']['calibration97.npz'],
                                 fit_sealed_SHA256=sha(HERE/'fit_sealed.json'),reachability=dict(
                                 baseline_errors=len(wrong),possible=len(possible),
                                 by_class={k:dict(wrong=sum(r['true_class']==k for r in wrong),
                                                 possible=sum(r['true_class']==k for r in possible)) for k in CLASS_NAMES}),
                                 overall=overall,calibration_clipped=clipped,
                                 passes_exploratory_rule=passed,phase='fixed exploratory transformation',
                                 elapsed_seconds=time.monotonic()-start))
    print((HERE/'outcome.json').read_text(encoding='utf8'))


if __name__=='__main__':
    main()

