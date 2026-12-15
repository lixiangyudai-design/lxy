"""Replay the historical fit-only anchor and candidate; never fit a selector."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import torch
from torch.func import functional_call

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'ei_current_three_module_factorial_batchfixed_20261116'
sys.path.insert(0,str(OLD))
import run_factorial as legacy

CLASSES = ['no_amd','dry_amd','pcv','wet_amd']


def verify_arrays(d, n):
    assert len(d['ids']) == len(set(d['ids'])) == n
    assert all(np.isfinite(d[k]).all() for k in ('f','o','g','cf','oc','base'))
    assert all(d[k].dtype == np.float32 for k in ('f','o','g','cf','oc','base'))
    assert np.array_equal(legacy.fused(*(legacy.tensor(d[k]) for k in ('f','o','g'))).numpy(),d['base'])


def fit_scaler(x):
    return x.mean(0),np.maximum(x.std(0),1e-6)


def raw_inputs(d):
    scores = np.concatenate((d['f']-d['f'].mean(1,keepdims=True), d['o']-d['o'].mean(1,keepdims=True), d['g']),1)
    cls = np.concatenate((d['cf'],d['oc']),1)
    return scores.astype(float),cls.astype(float)


def change_stats(mask,y,source,target):
    old = (source==y) & mask
    new = (target==y) & mask
    return dict(n=int(mask.sum()), baseline_correct=int(old.sum()),candidate_correct=int(new.sum()),
                repaired=int((~old&new).sum()),harmed=int((old&~new).sum()),
                predictions_changed=int(((source!=target)&mask).sum()))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    legacy.O = HERE
    inputs = HERE/'server_results'
    if not inputs.is_dir():
        inputs = HERE
    completion = legacy.rj(inputs/'backbone_completed.json')
    assert not completion['selector_trained'] and not completion['excluded_subsets_evaluated']
    fitpath = inputs/'fit390.npz'
    assert legacy.sha(fitpath) == completion['exports'][fitpath.name]
    d = legacy.load(fitpath)
    verify_arrays(d,390)
    assert np.bincount(d['labels'],minlength=4).tolist()==[99,12,92,187]

    folder = HERE/'candidate'
    folder.mkdir()
    f,o,g = (legacy.tensor(d[key]) for key in ('f','o','g'))
    y = legacy.tensor(d['labels'])
    ci,groups,unreachable = legacy.target_groups(d['f'],d['o'],d['g'],d['base'],d['labels'])
    anchor = legacy.RouteConditionedResidual().float().eval()
    with torch.inference_mode():
        assert np.array_equal(anchor(f,o,g)['prediction'].numpy(),d['base'])
    def anchor_loss(m,params=None):
        score = m(f,o,g) if params is None else functional_call(m,params,(f,o,g),strict=True)
        return dict(z=score['prediction'])

    anchor = legacy.fit_lp(anchor,anchor_loss,ci,groups,y,folder/'anchor')
    with torch.inference_mode():
        delta = anchor(f,o,g)['delta']
        kappa,upper,closed = legacy.safe_scale(d['f'],d['o'],d['g'],d['labels'],d['base'],delta.numpy())
        anchor_route = legacy.apply_route_residual(g,delta*np.float32(kappa))
        anchor_logits = legacy.fused(f,o,anchor_route)
        stay = d['base'].argmax(1)==d['labels']
        assert not (stay & (anchor_logits.numpy().argmax(1)!=d['labels'])).any()

    rng = np.random.default_rng(0)
    rs = rng.standard_normal((10,8))/np.sqrt(10.)
    rh = rng.standard_normal((1536,8))/np.sqrt(1536.)
    s,h = raw_inputs(d)
    sm,ss = fit_scaler(s@rs)
    hm,hs = fit_scaler(h@rh)
    cm,cs = fit_scaler((s@rs-sm)/ss+(h@rh-hm)/hs)
    def context(data):
        s,h = raw_inputs(data)
        return legacy.tensor((((s@rs-sm)/ss+(h@rh-hm)/hs-cm)/cs).astype(np.float32))

    x = context(d)
    raw = legacy.MatchedContextReadout().float().eval()
    with torch.inference_mode():
        assert torch.equal(raw(x,f,o,anchor_route)['logits'], anchor_logits)
    def raw_loss(m,params=None):
        args = (x,f,o,anchor_route)
        score = m(*args) if params is None else functional_call(m,params,args,strict=True)
        return dict(z=score['logits'])

    raw = legacy.fit_lp(raw,raw_loss,ci,groups,y,folder/'RAW')
    legacy.npz(folder/'fit_scaling.npz',rs=rs,rh=rh,sm=sm,ss=ss,hm=hm,hs=hs,cm=cm,cs=cs,kappa=kappa)
    with torch.inference_mode():
        fit_candidate = raw(x,f,o,anchor_route)['logits'].numpy()
    fit_stat = change_stats(np.ones(len(y),dtype=bool),d['labels'],anchor_logits.numpy().argmax(1),fit_candidate.argmax(1))
    oldfiles = ('run_factorial.py','route_residual.py','stable_route_kernel.py','matched_readout.py','affine_readout.py','interval_helpers.py')
    legacy.wj(HERE/'candidate_fit_receipt.json',dict(
        method='historical LP anchor and matched score+CLS residual; selector untouched',
        fit_records=len(y),fit_source_sha256=legacy.sha(fitpath),
        action_targets=int(len(ci)),action_target_classes=dict(Counter(CLASSES[int(y[i])] for i in ci)),
        fitting_unreachable_median_errors=int(unreachable),kappa=float(kappa),upper=float(upper),closed=bool(closed),
        fit_stats=fit_stat, fit_only=True, calibration_loaded_after_freeze=True,
        inherited_source_SHA256={name:legacy.sha(OLD/name) for name in oldfiles},
        frozen_files_SHA256={p:legacy.sha(folder/p) for p in ('anchor/terminal.pt','RAW/terminal.pt','fit_scaling.npz')},
        anchor=legacy.rj(folder/'anchor/receipt.json'),raw=legacy.rj(folder/'RAW/receipt.json')))
    # The fit and scaler are now serialized and frozen. Calibration starts here.
    calpath = inputs/'calibration97.npz'
    assert legacy.sha(calpath) == completion['exports'][calpath.name]
    c = legacy.load(calpath)
    verify_arrays(c,97)
    assert not (set(d['ids']) & set(c['ids']))
    assert np.bincount(c['labels'],minlength=4).tolist()==[25,3,22,47]
    fc,oc,gc = (legacy.tensor(c[key]) for key in ('f','o','g'))
    with torch.inference_mode():
        ar = legacy.apply_route_residual(gc,anchor(fc,oc,gc)['delta']*np.float32(kappa))
        az = legacy.fused(fc,oc,ar).numpy()
        out = raw(context(c),fc,oc,ar)
        pz = out['logits'].numpy()
    y = c['labels']
    base,anch,cand = c['base'].argmax(1), az.argmax(1), pz.argmax(1)
    rows = []
    for name,mask in [('ALL',np.ones(len(y),dtype=bool))]+[(name,y==i) for i,name in enumerate(CLASSES)]:
        rows.append(dict(class_name=name,median_correct=int((mask&(base==y)).sum()),
            **change_stats(mask,y,anch,cand)))
    legacy.wc(HERE/'per_class_coverage.csv',rows)
    per = []
    for i,rid in enumerate(c['ids']):
        row = dict(id=rid, true_class=CLASSES[y[i]], oct_count=int(c['counts'][i]),
                   median=CLASSES[base[i]],anchor=CLASSES[anch[i]],candidate=CLASSES[cand[i]],
                   repaired=int(anch[i]!=y[i] and cand[i]==y[i]),
                   harmed=int(anch[i]==y[i] and cand[i]!=y[i]))
        for prefix, logits in [('median',c['base']),('anchor',az),('candidate',pz),('CFP',c['f']),('OCT',c['o'])]:
            row.update({f'{prefix}_{name}_logit':float(logits[i,j]) for j,name in enumerate(CLASSES)})
        row.update(original_CFP_route=float(c['g'][i,0]),anchor_CFP_route=float(ar[i,0]),candidate_CFP_route=float(out['route'][i,0]))
        per.append(row)
    legacy.wc(HERE/'calibration_pairs.csv',per)
    legacy.npz(HERE/'calibration_pairs.npz',ids=c['ids'],labels=y,median_logits=c['base'],anchor_logits=az,
               candidate_logits=pz,anchor_route=ar.numpy(),candidate_route=out['route'].numpy())
    metrics = {name:{key:float(value) for key,value in legacy.evaluate(z,y)['metrics']['softmax'].items()
                    if key in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy')}
               for name,z in [('median',c['base']),('anchor',az),('candidate',pz)]}
    stats = change_stats(np.ones(len(y),dtype=bool),y,base,cand)
    legacy.wj(HERE/'coverage.json',dict(anchor_to_candidate=rows[0],median_to_candidate=stats,per_class=rows[1:],
        metrics=metrics,positive_negative_signs_from_anchor=[rows[0]['repaired'],rows[0]['harmed']],
        scores_exact_anchor_to_candidate=bool(np.array_equal(az,pz)),patient_independence='UNKNOWN',
        evaluation='historically accessed research calibration role; excluded from all this run fits',
        calibration_SHA256=legacy.sha(calpath),Pair_CSV_SHA256=legacy.sha(HERE/'calibration_pairs.csv'),
        selector_trained=False,development122_used=False,Test_used=False,mixed119_used=False))
    print(json.dumps(rows),flush=True)


if __name__=='__main__':
    main()

