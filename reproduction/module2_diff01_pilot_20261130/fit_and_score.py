"""Fit and evaluate the single locked Diff-01 module-two pilot."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent
REP=HERE.parent
MATRIX=REP/'ei_improved_three_module_factorial_20261130'
M1=REP/'msra_extra_oct_selector_formal_20261128'
sys.path[:0]=[str(MATRIX),str(M1)]
import score_matrix as shared
from frozen_selector import features,decision
from median_readout import CenteredMedianEvidence

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def arrays(p,h):
    assert sha(p)==h,p
    with np.load(p,allow_pickle=False) as data:
        return dict(data)

def write_json(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)

def write_csv(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def selected_train(protocol):
    files=protocol['input_sha256s']
    tkey='ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download/MSRA_ON_train610.npz'
    rkey='ei_raw_patch_region_probe_20261108/verified_download/train_raw_regions.npz'
    t=arrays(REP/tkey,files[tkey])
    regions=arrays(REP/rkey,files[rkey])
    coeff=arrays(M1/'coefficients.npz',files['module1_coefficients'])
    assert all(np.array_equal(t[k],regions[k]) for k in ('ids','labels','counts','offsets','native_per_view_OCT_logits'))
    remote=HERE/'verified_remote'
    sums=read(remote/'SHA256.json')
    assert all(sha(remote/k)==h for k,h in sums.items())
    receipt=read(remote/'completed.json')
    assert receipt['baseline_bitwise_replay'] and receipt['source_model_intact'] and not receipt['test_read']
    assert receipt['n_optimizer_updates']==0
    rank=arrays(remote/'rank_dual_train.npz',receipt['output_SHA256'])
    assert rank['indices'].tolist()==sorted(x['train_index'] for x in protocol['rank_pending'])
    assert np.array_equal(rank['ids'],t['ids'][rank['indices']])
    chosen,sc,g=features(t['single_logits'],t['native_per_view_OCT_logits'],regions['OCT_regions'],t['counts'],t['offsets'])
    need=chosen[(t['counts'][chosen]==2)&(t['single_logits'][chosen].argmax(1)==2)&(decision(coeff,sc,g)>0)]
    assert np.array_equal(np.sort(need),rank['indices'])
    data={key:t[k].copy() for key,k in [('single','single_logits'),('f','CFP_logits'),('mean_oct','OCT_mean_logits'),
                                      ('g','route'),('slice_scores','native_per_view_OCT_logits'),
                                      ('offsets','offsets'),('counts','counts')]}
    assert len(t['ids'])==len(set(t['ids']))==610
    training_switch=rank['single'].argmax(1)==3
    switch=rank['indices'][training_switch]
    for key in ('single','f','mean_oct','g'):
        data[key][switch]=rank[key][training_switch]
    for row,idx in enumerate(rank['indices']):
        if training_switch[row]:
            l,h=data['offsets'][idx:idx+2]
            assert h-l==2
            data['slice_scores'][l:h]=rank['slice_scores'][row]
    data['ids']=t['ids'];data['labels']=t['labels']
    data['rank_chosen']=np.isin(np.arange(len(t['ids'])),switch)
    data['base_agg_reference']=t['baseline_logits']
    return data,receipt

def originals(d):
    q=torch.from_numpy
    samples=[q(d['slice_scores'][lo:hi]) for lo,hi in zip(d['offsets'][:-1],d['offsets'][1:])]
    with torch.inference_mode():
        adjusted=CenteredMedianEvidence()(q(d['mean_oct']),samples)
        combined=(torch.stack((q(d['f']),adjusted),dim=1)*q(d['g']).unsqueeze(-1)).sum(1).numpy()
    return d['single'],combined

def examples(d,alt,ref):
    a=alt.argmax(1)
    b=ref.argmax(1)
    c=[d['slice_scores'][i:j].argmax(1).tolist() for i,j in zip(d['offsets'][:-1],d['offsets'][1:])]
    conflict=np.array([sorted(k)==[2,3] for k in c])
    active=conflict & (a!=b) & np.isin(a,[2,3]) & np.isin(b,[2,3])
    gaps=softmax(alt.astype(float),axis=1).max(1)-softmax(ref.astype(float),axis=1).max(1)
    ix=np.arange(len(a))
    cfp=d['f'][ix,a]-d['f'][ix,b]
    x=np.column_stack((gaps,cfp))
    y=(a==d['labels']).astype(int)-(b==d['labels']).astype(int)
    return active,x,y,c

def scores(variant,pred,ref,y):
    met=shared.evaluate(pred,y)['metrics']['softmax']
    before=ref.argmax(1)==y
    after=pred.argmax(1)==y
    return dict(variant=variant,correct=int(after.sum()),accuracy=met['accuracy'],mAP=met['mAP'],
        mAUC=met['mAUC'],Macro_Precision=met['Precision'],Macro_Recall=met['Recall'],Macro_F1=met['F1'],
        mS2=met['mS2'],PCV_recall=met['recall'][2],wet_recall=met['recall'][3],
        PCV_to_wet=met['confusion_matrix'][2][3],wet_to_PCV=met['confusion_matrix'][3][2],
        repaired=int((~before&after).sum()),new_errors=int((before&~after).sum()))

def model():
    return make_pipeline(StandardScaler(),Ridge(alpha=1,fit_intercept=True))

def main():
    protocol=read(HERE/'protocol.json')
    assert protocol['test_read'] is False
    t,remote=selected_train(protocol)
    a,b=originals(t)
    base_rows=(t['counts']==2)&~t['rank_chosen']
    assert np.array_equal(b[base_rows],t['base_agg_reference'][base_rows])
    train,x,y,sl=examples(t,a,b)
    y_train=y[train]
    counts={str(i):int((y_train==i).sum()) for i in (-1,0,1)}
    assert counts['-1']>0 and counts['1']>0,counts
    model_all=model().fit(x[train],y_train)
    pos=np.flatnonzero(train)
    loo=np.zeros(len(y_train))
    for fit,left in LeaveOneOut().split(pos):
        one=model().fit(x[pos[fit]],y[pos[fit]])
        loo[left]=one.predict(x[pos[left]])
    tr=[]
    for k,i in enumerate(pos):
        tr.append(dict(record_id=t['ids'][i],rank_chosen=bool(t['rank_chosen'][i]),objective_delta=int(y[i]),
                       confidence_difference=x[i,0],cfp_difference=x[i,1],head_loo_score=loo[k],
                       head_loo_revert=bool(loo[k]>0)))
    write_csv('training_disagreement_events.csv',tr)
    source=arrays(MATRIX/'verified_remote/development79.npz',protocol['input_sha256s']['dev79'])
    dev=shared.branch(source,True)
    dev.update(ids=source['ids'],labels=source['labels'],rank_chosen=source['m1_switched'])
    assert set(t['ids']).isdisjoint(dev['ids']) and len(dev['ids'])==79
    a,b=originals(dev)
    mask,x,y,sl=examples(dev,a,b)
    predicted=np.zeros(len(y))
    if mask.any():
        predicted[mask]=model_all.predict(x[mask])
    switched=mask&(predicted>0)
    new=np.where(switched[:,None],a,b)
    all_revert=np.where(mask[:,None],a,b)
    assert np.array_equal(new[~switched],b[~switched])
    assert np.array_equal(new[switched],a[switched])
    for key,z in [('improved_module1',a),('aggregate',b),('always_revert_on_conflict',all_revert),('diff01',new)]:
        target=scores(key,z,b,dev['labels'])
        if key=='improved_module1':
            summary=[]
        summary.append(target)
    y_eval=dev['labels']
    detail=[]
    for i in range(len(y_eval)):
        key=shared.CLASS_NAMES
        detail.append(dict(record_id=dev['ids'][i],truth=key[y_eval[i]],OCT_count=int(dev['counts'][i]),
            rank_chosen=bool(dev['rank_chosen'][i]),eligible=bool(mask[i]),diff01_score=predicted[i] if mask[i] else '',
            head_selected_module1=bool(switched[i]),module1=key[a[i].argmax()],
            aggregation=key[b[i].argmax()],diff01=key[new[i].argmax()],
            per_slice='|'.join(key[q] for q in sl[i]),observed_gain_if_revert=int(y[i]) if mask[i] else ''))
    write_csv('development_predictions.csv',detail)
    write_csv('overall_metrics.csv',summary)
    scaler=model_all.named_steps['standardscaler']
    ridge=model_all.named_steps['ridge']
    result=dict(train_eligible=int(train.sum()),train_outcomes=counts,training_records=610,
                training_rank_switches_dual_only=int(t['rank_chosen'].sum()),
                leave_one_head_net_correct=int(y_train[loo>0].sum()),
                leave_one_head_prediction_changes=int((loo>0).sum()),
                dev_eligible=int(mask.sum()),dev_diff01_switches=int(switched.sum()),
                dev_outcomes={str(i):int((mask&(y==i)).sum()) for i in (-1,0,1)},
                upstream_saw_train=True,roi_mask_from_labels=False,test_read=False,
                fit_protocol_sha256=sha(HERE/'protocol.json'),remote_receipt_sha256=sha(HERE/'verified_remote/completed.json'),
                coefficients=dict(scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
                                  weights=ridge.coef_.tolist(),intercept=float(ridge.intercept_)),
                results=summary)
    write_json('receipt.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    main()

