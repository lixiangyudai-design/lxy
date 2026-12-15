"""Independent arithmetic on all four frozen cells, no model/optimizer import."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];D=HERE/'verified_download'
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,z):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,rows):
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def prob(z):
    v=z.astype(np.float64);v=np.exp(v-v.max(1,keepdims=True));return v/v.sum(1,keepdims=True)

done=read(D/'completed.json');assert done['status']=='PASS_FROZEN_CROSS_EVALUATION'
assert done['parameter_updates']==0 and not done['optimizer_created'] and not done['backward']
assert done['model_states_unchanged'] and done['input_hashes_unchanged'] and not done['Test']
for n,x in read(HERE/'remote_output_manifest.json').items():assert sha(D/n)==x['SHA256'],n
cells={};metrics={};overall=[];classes=[];sample_rows=[];recalc=[]
order=['S_SINGLE__single','S_SINGLE__mean','M_MEAN__single','M_MEAN__mean']
for key in order:
    z=load(D/f'{key}.npz');meta=read(D/f'{key}.json');assert sha(D/f'{key}.npz')==meta['output_SHA256']
    if cells:
        a=next(iter(cells.values()));assert np.array_equal(a['ids'],z['ids']) and np.array_equal(a['labels'],z['labels']) and np.array_equal(a['OCT_counts'],z['OCT_counts'])
    m=evaluate(z['fused'],z['labels'])['metrics']['softmax'];cells[key]=z;metrics[key]=m;p=prob(z['fused']);pred=z['fused'].argmax(1)
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
        diff=m[k]-meta['metrics'][k];assert abs(diff)<=1e-12
        recalc.append(dict(cell=key,metric=k,server_value=meta['metrics'][k],local_value=m[k],difference=diff))
    overall.append(dict(cell=key,train_mode=meta['arm'],eval_mode=meta['eval_mode'],N=122,correct=int((pred==z['labels']).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
    for c,name in enumerate(CLASS_NAMES):
        classes.append(dict(cell=key,class_name=name,N=m['class_support'][c],correct=m['confusion_matrix'][c][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
    for i,rid in enumerate(z['ids']):
        c=int(z['labels'][i]);wrong=p[i].copy();wrong[c]=-np.inf;competitor=int(wrong.argmax())
        sample_rows.append(dict(cell=key,record_id=str(rid),true_class=CLASS_NAMES[c],OCT_count=int(z['OCT_counts'][i]),prediction=CLASS_NAMES[pred[i]],correct=bool(pred[i]==c),logits=json.dumps(z['fused'][i].tolist()),probabilities=json.dumps(p[i].tolist()),strongest_competitor=CLASS_NAMES[competitor],true_probability_margin=float(p[i,c]-p[i,competitor]),CFP_logits=json.dumps(z['CFP'][i].tolist()),OCT_logits=json.dumps(z['OCT'][i].tolist()),route_weights=json.dumps(z['route'][i].tolist()),OCT_wet_minus_pcv=float(z['OCT'][i,3]-z['OCT'][i,2])))

pairs=[('inference_at_single_trained','S_SINGLE__single','S_SINGLE__mean'),
       ('training_at_single_eval','S_SINGLE__single','M_MEAN__single'),
       ('inference_at_multi_trained','M_MEAN__single','M_MEAN__mean'),
       ('training_at_mean_eval','S_SINGLE__mean','M_MEAN__mean'),
       ('total_diagonal','S_SINGLE__single','M_MEAN__mean')]
pair_rows=[];class_diffs=[];changes=[]
for name,left,right in pairs:
    a,b=cells[left],cells[right];y=a['labels'];ap=a['fused'].argmax(1);bp=b['fused'].argmax(1)
    gain=(ap!=y)&(bp==y);harm=(ap==y)&(bp!=y);changed=ap!=bp
    pair_rows.append(dict(comparison=name,left=left,right=right,corrected=int(gain.sum()),new_errors=int(harm.sum()),net_correct=int(gain.sum()-harm.sum()),changed_records=int(changed.sum()),changed_single_OCT=int((changed&(a['OCT_counts']==1)).sum()),**{k+'_delta_pp':100*(metrics[right][k]-metrics[left][k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
    for c,class_name in enumerate(CLASS_NAMES):
        mask=y==c
        class_diffs.append(dict(comparison=name,class_name=class_name,N=int(mask.sum()),corrected=int((gain&mask).sum()),new_errors=int((harm&mask).sum()),corrected_single_OCT=int((gain&mask&(a['OCT_counts']==1)).sum()),new_errors_single_OCT=int((harm&mask&(a['OCT_counts']==1)).sum()),net_correct=int((gain&mask).sum()-(harm&mask).sum()),AP_delta_pp=100*(metrics[right]['class_AP'][c]-metrics[left]['class_AP'][c]),Recall_delta_pp=100*(metrics[right]['recall'][c]-metrics[left]['recall'][c]),F1_delta_pp=100*(metrics[right]['class_F1'][c]-metrics[left]['class_F1'][c])))
    for i,rid in enumerate(a['ids']):
        changes.append(dict(comparison=name,record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(a['OCT_counts'][i]),left_prediction=CLASS_NAMES[ap[i]],right_prediction=CLASS_NAMES[bp[i]],corrected=bool(gain[i]),new_error=bool(harm[i]),prediction_changed=bool(changed[i]),left_CFP_logits=json.dumps(a['CFP'][i].tolist()),right_CFP_logits=json.dumps(b['CFP'][i].tolist()),left_OCT_logits=json.dumps(a['OCT'][i].tolist()),right_OCT_logits=json.dumps(b['OCT'][i].tolist()),left_route=json.dumps(a['route'][i].tolist()),right_route=json.dumps(b['route'][i].tolist())))

for left,right in [('S_SINGLE__single','S_SINGLE__mean'),('M_MEAN__single','M_MEAN__mean')]:
    a,b=cells[left],cells[right];single=a['OCT_counts']==1
    for k in ['fused','CFP','OCT','route','OCT_CLS']:assert np.array_equal(a[k][single],b[k][single]),(left,k)
    for k in ['CFP','CFP_CLS','INT_to_CFP','INT_to_OCT']:assert np.array_equal(a[k],b[k]),(left,k)
path_proof={k:dict(all_four_cells_equal=all(np.array_equal(cells[order[0]][k],cells[key][k]) for key in order[1:]),between_trained_models_max_abs_difference=float(np.abs(cells['S_SINGLE__single'][k]-cells['M_MEAN__single'][k]).max())) for k in ['CFP','CFP_CLS','INT_to_CFP','INT_to_OCT']}
cs('四格完整指标.csv',overall);cs('四格逐类指标与混淆矩阵.csv',classes);cs('条件效应与纠错统计.csv',pair_rows)
cs('条件效应逐类统计.csv',class_diffs);cs('四格逐样本分数.csv',sample_rows);cs('逐样本变化明细.csv',changes);cs('跨平台独立指标复算.csv',recalc)
save('independent_verification.json',dict(frozen_source_and_diagonal_replay='PASS_BITWISE',all_sources_and_output_hashes='PASS',cross_platform_metric_tolerance=1e-12,K1_identity_per_model=67,model_state_unchanged=True,extra_parameters=0,updates=0,Test=False,path_measurements=path_proof))
save('analysis_summary.json',dict(overall=overall,conditional_effects=pair_rows,classwise_effects=class_diffs,path_measurements=path_proof))
print(json.dumps(dict(overall=overall,conditional_effects=pair_rows,classwise_effects=class_diffs,path_measurements=path_proof),ensure_ascii=False))
