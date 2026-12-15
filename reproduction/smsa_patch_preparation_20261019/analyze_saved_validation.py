"""Independent local CPU analysis of saved validation arrays; no model inference."""
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'small_verified'
ROOT = HERE.parents[1]


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def calc(scores, labels):
    assert scores.shape == (79,4) and labels.shape == (79,) and np.isfinite(scores).all()
    cm = np.bincount(4*labels+scores.argmax(1),minlength=16).reshape(4,4)
    tp = cm.diagonal().astype(float)
    rec = tp/cm.sum(1)
    tn = cm.sum()-cm.sum(0)-cm.sum(1)+tp
    sp = tn/(cm.sum()-cm.sum(1))
    s2 = np.divide(2*rec*sp,rec+sp,out=np.zeros(4),where=(rec+sp)>0)
    onehot=np.eye(4)[labels]
    ap=average_precision_score(onehot,scores,average=None)
    return {'mAP':float(ap.mean()),'mAUC':float(roc_auc_score(onehot,scores,average='macro')),
            'mS2':float(s2.mean()),'recall':rec.tolist(),'specificity':sp.tolist(),
            'class_S2':s2.tolist(),'class_AP':ap.tolist(),'confusion_matrix':cm.tolist(),
            'accuracy':float(tp.sum()/len(labels))}


def main():
    ref=read(HERE/'baseline_seed0_validation_reference.json')
    baseline_path=ROOT/'reproduction/mS2_audit_20261019/baseline_cosine_nll_seed0_val_raw.npz'
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest()==ref['raw_validation_array_sha256']
    with np.load(baseline_path,allow_pickle=False) as z:
        baseline={k:z[k].copy() for k in ['ids','labels','fused_logits']}
    bm=calc(baseline['fused_logits'],baseline['labels'])
    for k,v in ref['validation_metrics'].items():
        assert np.allclose(v,bm[k],atol=1e-10,rtol=0), k
    rows=[];same=None;arrays={}
    for step in range(0,1471,147):
        f=SOURCE/'screen'/f'validation_step{step:04d}'
        with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
            a={k:z[k].copy() for k in ['ids','labels','scores']}
        assert len(set(a['ids']))==79
        if same is None:same=a
        assert np.array_equal(a['ids'],same['ids']) and np.array_equal(a['labels'],same['labels'])
        m=calc(a['scores'],a['labels']);saved=read(f.with_suffix('.json'))
        for k,v in saved['metrics'].items():assert np.allclose(v,m[k],rtol=0,atol=1e-10),(step,k)
        rows.append({'iteration':step,'metrics':m});arrays[step]=a
    best=max(rows,key=lambda r:r['metrics']['mAP'])
    done=read(SOURCE/'screen/completed.json');audit=read(SOURCE/'server_completion_audit.json')
    assert best['iteration']==done['best_by_original_validation_mAP']['iteration']==441
    assert best['iteration']==audit['best']['iteration']
    current=arrays[441]
    assert set(current['ids'])==set(baseline['ids'])
    index={v:i for i,v in enumerate(baseline['ids'])}
    order=np.array([index[v] for v in current['ids']])
    y=current['labels'];assert np.array_equal(y,baseline['labels'][order])
    oldpred=baseline['fused_logits'][order].argmax(1);newpred=current['scores'].argmax(1)
    result={'state':'independently_verified','completed_time':done['time'],'seed':0,'iterations':1470,
            'validation_cases':79,'validation_points':11,'baseline_raw_sha_matches':True,
            'all_ids_and_labels_match_historical_reference':True,'best_by_raw_val_mAP':best,
            'final1470':rows[-1],'historical_baseline_best441':bm,
            'best_difference_pp':{k:100*(best['metrics'][k]-bm[k]) for k in ['mAP','mAUC','mS2','accuracy']},
            'recall_difference_pp':(100*(np.array(best['metrics']['recall'])-bm['recall'])).tolist(),
            'class_AP_difference_pp':(100*(np.array(best['metrics']['class_AP'])-bm['class_AP'])).tolist(),
            'case_prediction_changes':{'changed_prediction_count':int((oldpred!=newpred).sum()),
                                       'correct_to_wrong':int(((oldpred==y)&(newpred!=y)).sum()),
                                       'wrong_to_correct':int(((oldpred!=y)&(newpred==y)).sum())},
            'trajectory':rows,'no_new_inference':True,'no_test':True,
            'decision':'No benefit for this fixed seed0 SMSA adapter configuration; do not extend or retune automatically.',
            'limits':['Historical baseline rather than new paired rerun.','One exploratory seed selected after historical Test review.',
                      'No Test improvement, general failure of all SMSA designs, or causal mechanism conclusion.']}
    for k,v in done['difference_pp'].items():assert abs(v-result['best_difference_pp'][k])<1e-10
    (HERE/'validation_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['completed_time','best_by_raw_val_mAP','final1470','historical_baseline_best441','best_difference_pp','class_AP_difference_pp','case_prediction_changes']},ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
