"""Attribute saved score movements to corrected and unchanged decisions."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'ei_m3_score_only_matched_20261123'
METRICS = HERE.parent/'ei_current_three_module_factorial_batchfixed_20261116'
sys.path.insert(0,str(METRICS))
from single_label_metrics import CLASS_NAMES, evaluate

PCV = 2
ARMS = ('permuted_layout','true_layout')
GROUPS = ('corrected','same_prediction_changed_score','untouched')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name,rows):
    with (HERE/name).open('x',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(source):
    paths = source/'calibration_outputs.npz',source/'outcome.json'
    prior = json.loads(paths[1].read_text(encoding='utf8'))
    assert sha(paths[0])==prior['files']['calibration_outputs.npz']
    with np.load(paths[0],allow_pickle=False) as cache:
        ids,labels,base = (cache[k].copy() for k in ('ids','labels','baseline'))
        outputs = {name:cache[name].copy() for name in ARMS}
    assert len(ids)==len(set(ids))==97 and base.shape==(97,4)
    assert np.bincount(labels,minlength=4).tolist()==[25,3,22,47]
    assert all(np.isfinite(a).all() for a in [base,*outputs.values()])
    return ids,labels,base,outputs,prior,paths


def replay(base,candidate,flip,same):
    a = base.astype(float)
    assert not (flip&same).any()
    changed = flip|same
    assert np.array_equal(a[~changed],candidate[~changed])
    return {
        'original':a,
        'only_corrected':np.where(flip[:,None],candidate,a),
        'only_same_prediction':np.where(same[:,None],candidate,a),
        'full_candidate':candidate,
    }


def prefer(x,y):
    comparison = np.sign(x-y)
    return (comparison+1)/2


def detail_pairwise(probs_start,probs_end,label,groups,ids,condition):
    pos = np.flatnonzero(label==PCV)
    neg = np.flatnonzero(label!=PCV)
    positive,negative = np.ix_(pos,neg)
    k = len(pos)*len(neg)
    a = prefer(probs_start[positive],probs_start[negative])
    b = prefer(probs_end[positive],probs_end[negative])
    diff = b-a
    assert set(np.unique(diff)) <= {-1,-.5,0,.5,1}
    group_grid = []
    pairs = []
    for i,gi in enumerate(GROUPS):
        for j,gj in enumerate(GROUPS):
            for label_index,name in enumerate(CLASS_NAMES):
                if label_index==PCV:
                    continue
                m = (groups[pos,None]==gi)&(groups[None,neg]==gj)&(label[None,neg]==label_index)
                if not m.any():
                    continue
                counts = diff[m]
                group_grid.append(dict(condition=condition,PCV_positive_group=gi,negative_group=gj,
                      negative_class=name,N=int(m.sum()),improved_pairs=int((counts>0).sum()),
                      worsened_pairs=int((counts<0).sum()),
                      AUC_equivalent_delta=float(counts.sum()),
                      PCV_AUC_delta_pp=float(100*counts.sum()/k)))
    after_gain = np.zeros(len(ids))
    after_loss = np.zeros(len(ids))
    for i,j in zip(*np.where(diff!=0)):
        p,n = pos[i],neg[j]
        positive_moved = bool(probs_start[p]!=probs_end[p])
        negative_moved = bool(probs_start[n]!=probs_end[n])
        assert positive_moved or negative_moved
        value = float(diff[i,j])
        # Bookkeeping only: split equally if the scores of both cases moved.
        contribution = after_gain if value>0 else after_loss
        if positive_moved:
            contribution[p] += abs(value)/(1+negative_moved)
        if negative_moved:
            contribution[n] += abs(value)/(1+positive_moved)
        pairs.append(dict(condition=condition,positive_id=ids[p],negative_id=ids[n],negative_class=CLASS_NAMES[label[n]],
            positive_group=groups[p],negative_group=groups[n],
            positive_baseline=float(probs_start[p]),positive_candidate=float(probs_end[p]),
            negative_baseline=float(probs_start[n]),negative_candidate=float(probs_end[n]),
            baseline_pair_credit=float(a[i,j]),candidate_pair_credit=float(b[i,j]),delta_pair_credit=value))
    assert sum(r['AUC_equivalent_delta'] for r in group_grid)==diff.sum()
    assert np.isclose((after_gain-after_loss).sum(),diff.sum())
    return dict(baseline=float(a.mean()),candidate=float(b.mean()),denominator=k,
                wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                net_pair_credit=float(diff.sum())),group_grid,pairs,after_gain,after_loss


def metric_row(arm,name,z,y):
    m = evaluate(z,y)['metrics']['softmax']
    return dict(condition=arm,counterfactual=name,correct=int((z.argmax(1)==y).sum()),
        PCV_AP=m['class_AP'][PCV],PCV_AUC=m['class_AUC'][PCV],
        PCV_Recall=m['recall'][PCV],mAP=m['mAP'],mAUC=m['mAUC'],Macro_F1=m['F1'],
        wet_AP=m['class_AP'][3],wet_AUC=m['class_AUC'][3])


def main():
    ids,y,base,outputs,old,sources=compare(SOURCE)
    base_ok=base.argmax(1)==y
    baseline_p=softmax(base.astype(float),axis=1)
    metrics,all_groups,all_pairs,cases,attribution = [],[],[],[],[]
    summary={}
    for name,candidate in outputs.items():
        changed=np.any(base.astype(float)!=candidate,axis=1)
        flip=base.argmax(1)!=candidate.argmax(1)
        assert (changed|~flip).all()
        assert np.array_equal(flip,(candidate.argmax(1)==y)&~base_ok)
        same=changed&~flip
        group=np.array(GROUPS)[np.where(flip,0,np.where(same,1,2))]
        assert int(flip.sum())==old['metrics'][name]['repaired']
        old_metrics = old['metrics'][name]
        scenarios=replay(base,candidate,flip,same)
        results={key:metric_row(name,key,z,y) for key,z in scenarios.items()}
        assert all(results['full_candidate'][key]==old_metrics[key] for key in ('correct','mAP','mAUC'))
        assert results['only_corrected']['correct']==results['full_candidate']['correct']
        assert results['only_same_prediction']['correct']==results['original']['correct']
        metrics.extend(results.values())
        probs=softmax(candidate,axis=1)
        assert np.allclose(probs[:,:2],baseline_p[:,:2],atol=1e-12,rtol=0)
        pair,gr,pr,gain,loss=detail_pairwise(baseline_p[:,PCV],probs[:,PCV],y,group,ids,name)
        assert np.isclose(pair['baseline'],results['original']['PCV_AUC'],atol=1e-12)
        assert np.isclose(pair['candidate'],results['full_candidate']['PCV_AUC'],atol=1e-12)
        all_groups.extend(gr)
        all_pairs.extend(pr)
        for key in ('PCV_AP','PCV_AUC','mAP','mAUC','wet_AP','wet_AUC'):
            ab,a,b,c=(results[s][key] for s in ('full_candidate','only_corrected','only_same_prediction','original'))
            both=ab-c
            only_flip=.5*((a-c)+(ab-b))
            only_same=.5*((b-c)+(ab-a))
            assert np.isclose(only_flip+only_same,both)
            attribution.append(dict(condition=name,metric=key,whole_delta_pp=100*both,
                  Flips_first_delta_pp=100*(a-c),Same_first_delta_pp=100*(b-c),
                  Corrected_two_order_mean_delta_pp=100*only_flip,
                  Unchanged_two_order_mean_delta_pp=100*only_same))
        for i,rid in enumerate(ids):
            current=probs[:,PCV].copy()
            current[i]=baseline_p[i,PCV]
            restoration=average_precision_score(y==PCV,current)-results['full_candidate']['PCV_AP']
            cases.append(dict(condition=name,record_id=rid,true_class=CLASS_NAMES[y[i]], group=group[i],
                  baseline=CLASS_NAMES[base[i].argmax()],candidate=CLASS_NAMES[candidate[i].argmax()],
                  baseline_PCV_probability=float(baseline_p[i,PCV]),candidate_PCV_probability=float(probs[i,PCV]),
                  delta_PCV_probability=float(probs[i,PCV]-baseline_p[i,PCV]),
                  PCV_AUC_gain_pair_credit=float(gain[i]),PCV_AUC_loss_pair_credit=float(loss[i]),
                  PCV_AUC_net_pair_credit=float(gain[i]-loss[i]),
                  PCV_AP_delta_pp_when_only_this_case_reset=float(100*restoration)))
        summary[name]=dict(groups={k:int((group==k).sum()) for k in GROUPS},pair_check=pair,
                           metrics=results,AP_AUC_attribution=[r for r in attribution if r['condition']==name])
    dump('counterfactual_metrics.csv',metrics)
    dump('ranking_contribution.csv',attribution)
    dump('pcv_auc_comparison_pairs.csv',all_pairs)
    dump('pcv_auc_pair_groups.csv',all_groups)
    dump('per_record_ranking_effect.csv',cases)
    payload=dict(scope='97 already used exploratory records; no inference, retraining or search',
                provenance={str(q):sha(q) for q in [*sources,METRICS/'single_label_metrics.py']},
                results=summary)
    with (HERE/'outcome.json').open('x',encoding='utf8') as response:
        json.dump(payload,response,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

