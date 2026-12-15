"""One matched score-only readout, one evaluation, frozen backbone."""
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PATCH = HERE.parent/'ei_m3_spatial_evidence_matched_20261123'
PRIOR = HERE.parent/'ei_m3_calibration97_pair_build_20261123'
sys.path.insert(0,str(PATCH))
import fit as fixed


def score_features(d):
    assert d['f'].shape==d['o'].shape==(len(d['ids']),4)
    return np.concatenate((d['f'],d['o']),axis=1).astype(np.float64)


def main():
    begin = time.monotonic()
    frozen = fixed.read(PRIOR/'server_results/backbone_completed.json')
    patch_fit = fixed.read(PATCH/'fit_sealed.json')
    patch_result = fixed.read(PATCH/'outcome.json')
    p = HERE/'protocol.json'
    assert patch_result['hashes']['fit_sealed.json']==fixed.sha(PATCH/'fit_sealed.json')
    assert patch_fit['protocol_SHA256']==fixed.sha(PATCH/'protocol.json')
    config = fixed.read(p)
    assert len(config['feature_order'])==8
    fit_path = PRIOR/'server_results/fit390.npz'
    train = fixed.arrays(fit_path,frozen['exports'][fit_path.name])
    assert len(set(train['ids']))==390
    mask = fixed.eligible(train['base']) & np.isin(train['labels'],[fixed.PCV,fixed.WET])
    y = (train['labels'][mask]==fixed.PCV).astype(int)
    count = dict(pcv=int(y.sum()),wet=int((y==0).sum()))
    assert count==patch_fit['fit_effective']==dict(pcv=91,wet=164)
    raw_x = score_features(train)[mask]
    scaler = fixed.StandardScaler().fit(raw_x)
    x = scaler.transform(raw_x)
    model = fixed.LogisticRegression(C=1.0,class_weight='balanced',random_state=0,solver='lbfgs',max_iter=1000)
    model.fit(x,y)
    assert model.coef_.shape==(1,8) and model.intercept_.shape==(1,)
    assert int(model.n_iter_[0])<1000 and np.array_equal(model.classes_,[0,1])
    fixed.write(HERE/'fit_sealed.json',dict(protocol_SHA256=fixed.sha(p),
        fit_source_SHA256=frozen['exports'][fit_path.name],
        patch_fit_SHA256=patch_result['hashes']['fit_sealed.json'],
        fit_eligibility_interface_SHA256=fixed.sha(PATCH/'fit.py'),
        counts=count,fit_mask_SHA256=hashlib.sha256(mask.tobytes()).hexdigest(),
        input_dimension=8,training_design_rank=int(np.linalg.matrix_rank(x)),
        scaler_mean=scaler.mean_.tolist(),scaler_std=scaler.scale_.tolist(),
        coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),iterations=int(model.n_iter_[0]),
        parameters=dict(model.get_params()),evaluation_unread_by_fit=True))
    # All method parameters are fixed before calibration arrays are loaded.
    cal_path = PRIOR/'server_results/calibration97.npz'
    d = fixed.arrays(cal_path,frozen['exports'][cal_path.name])
    assert len(set(d['ids']))==97 and not set(train['ids']) & set(d['ids'])
    dt = model.decision_function(scaler.transform(score_features(d)))
    z,active,blocked = fixed.apply(d['base'],dt)
    old = fixed.arrays(PATCH/'calibration_outputs.npz',patch_result['hashes']['calibration_outputs.npz'])
    assert all(np.array_equal(d[k],old[k]) for k in ('ids','labels'))
    assert np.array_equal(d['base'],old['baseline'])
    assert int(old['route_infeasible'].sum())==16
    assert np.array_equal(z[:,:2],d['base'][:,:2])
    assert np.allclose(fixed.softmax(z,axis=1)[:,:2],fixed.softmax(d['base'].astype(float),axis=1)[:,:2],atol=1e-12,rtol=0)

    predictions = {'baseline':old['baseline'],'score_only':z,
                   'permuted_layout':old['permuted_layout'],'true_layout':old['true_layout']}
    y = d['labels']
    h = old['route_infeasible']
    base_correct = old['baseline'].argmax(1)==y
    repaired = {}
    harmed = {}
    summary,rows,byclass,pairs = {},[],[],[]
    for name,scores in predictions.items():
        pred = scores.argmax(1)
        correct = pred==y
        repaired[name] = correct&~base_correct
        harmed[name] = ~correct&base_correct
        ev = fixed.evaluate(scores,y)['metrics']['softmax']
        summary[name] = dict(condition=name, N=len(y),correct=int(correct.sum()),
                             repaired=int(repaired[name].sum()),harmed=int(harmed[name].sum()),
                             hard_repairs=int((repaired[name]&h).sum()),
                             prediction_changes=int((pred!=old['baseline'].argmax(1)).sum()),
                             **{k:ev[k] for k in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy')})
        if name!='score_only':
            m = patch_result['metrics'][name]
            assert all(summary[name][k]==m[k] for k in ('correct','repaired','harmed','hard_repairs','mAP','mAUC'))
            assert summary[name]['F1']==m['macro_F1']
        for j,label in enumerate(fixed.CLASS_NAMES):
            m = y==j
            byclass.append(dict(condition=name,class_name=label,N=int(m.sum()),correct=int((correct&m).sum()),
                            repaired=int((repaired[name]&m).sum()),harmed=int((harmed[name]&m).sum()),
                            AP=ev['class_AP'][j],AUC=ev['class_AUC'][j],Precision=ev['class_precision'][j],
                            Recall=ev['recall'][j],F1=ev['class_F1'][j],S2=ev['class_S2'][j],
                            confusion_row=str(ev['confusion_matrix'][j])))

    overlap = {}
    for name in ('permuted_layout','true_layout'):
        a,b = repaired['score_only'],repaired[name]
        overlap[name] = dict(both_repair=int((a&b).sum()),score_only_repair=int((a&~b).sum()),
                             patch_only_repair=int((b&~a).sum()),both_hard_repair=int((a&b&h).sum()),
                             score_only_hard_repair=int((a&~b&h).sum()),patch_only_hard_repair=int((b&~a&h).sum()))
    for i,rid in enumerate(d['ids']):
        row = dict(record_id=rid,true_class=fixed.CLASS_NAMES[y[i]],route_infeasible=bool(h[i]),
                   eligible=bool(fixed.eligible(d['base'])[i]),score_active=bool(active[i]),score_blocked=bool(blocked[i]),
                   score_residual=float(dt[i]))
        for name,scores in predictions.items():
            row[name] = fixed.CLASS_NAMES[scores[i].argmax()]
            row[name+'_repaired'] = int(repaired[name][i])
            row[name+'_harmed'] = int(harmed[name][i])
            row.update({name+'_'+label+'_logit':float(scores[i,j]) for j,label in enumerate(fixed.CLASS_NAMES)})
        rows.append(row)
        if sum(int(repaired[k][i] or harmed[k][i]) for k in ('score_only','permuted_layout','true_layout')):
            pairs.append(row)
    fixed.csvdump(HERE/'calibration_metrics.csv',list(summary.values()))
    fixed.csvdump(HERE/'per_class_metrics.csv',byclass)
    fixed.csvdump(HERE/'calibration_per_record.csv',rows)
    if pairs:
        fixed.csvdump(HERE/'changed_cases.csv',pairs)
    with (HERE/'calibration_outputs.npz').open('xb') as stream:
        np.savez_compressed(stream,ids=d['ids'],labels=y,route_infeasible=h,score_residual=dt,**predictions)
    a,b = summary['baseline'],summary['score_only']
    fixed.write(HERE/'outcome.json',dict(metrics=summary,repair_overlap=overlap,fit_effective=count,
        score_only_passes=b['hard_repairs']>0 and b['harmed']==0 and b['mAP']>=a['mAP'] and b['F1']>=a['F1'],
        mAUC_not_lower=b['mAUC']>=a['mAUC'],calibration_roles_only=True,
        elapsed_seconds=time.monotonic()-begin,
        files={name:fixed.sha(HERE/name) for name in ('fit_sealed.json','calibration_metrics.csv','per_class_metrics.csv','calibration_per_record.csv','calibration_outputs.npz')}))
    print((HERE/'outcome.json').read_text(encoding='utf8'))


if __name__=='__main__':
    main()

