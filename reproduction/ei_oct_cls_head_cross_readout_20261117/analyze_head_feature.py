"""All-record readout arithmetic; fixed old/new routes, no model or fitting."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];D=HERE/'verified_download'
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,z):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,z):
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(z[0]));w.writeheader();w.writerows(z)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def fusion(cfp,oct_logits,route):
    with torch.inference_mode():
        s=torch.from_numpy(np.stack([cfp,oct_logits],1)).float()
        r=torch.from_numpy(route).float()
        return (s*r[:,:,None]).sum(1).numpy()

done=read(D/'completed.json');assert done['status']=='PASS_CACHED_OCT_HEAD_CROSS'
assert done['updates']==0 and not done['optimizer_created'] and not done['EI_or_backbone_forward']
assert all(z['status']=='PASS_BITWISE' and z['max_difference']==0 for z in done['diagonal_replay'])
for n,z in read(HERE/'remote_output_manifest.json').items():assert sha(D/n)==z['SHA256'],n
assert sha(D/'four_oct_readouts.npz')==done['output_SHA256']
assert sha(D/'original_heads_readonly_export.npz')==done['heads_export_SHA256']
cross=ROOT/'reproduction/ei_full_single_multi_cross_eval_20261117';manifest=read(cross/'remote_output_manifest.json')
A=load(cross/'verified_download/S_SINGLE__mean.npz');B=load(cross/'verified_download/M_MEAN__mean.npz')
for n in ['S_SINGLE__mean.npz','M_MEAN__mean.npz']:assert sha(cross/'verified_download'/n)==manifest[n]['SHA256']
z=load(D/'four_oct_readouts.npz');w=load(D/'original_heads_readonly_export.npz')
assert np.array_equal(z['ids'],A['ids']) and np.array_equal(z['labels'],A['labels'])
assert np.array_equal(A['ids'],B['ids']) and np.array_equal(A['labels'],B['labels'])
assert np.array_equal(A['CFP'],B['CFP'])
assert np.array_equal(z['HA_WA'],A['OCT']) and np.array_equal(z['HB_WB'],B['OCT'])
y=A['labels'];predA=A['fused'].argmax(1);predB=B['fused'].argmax(1)
gain=(predA!=y)&(predB==y);harm=(predA==y)&(predB!=y);assert (gain.sum(),harm.sum())==(7,11)
order=['HA_WA','HA_WB','HB_WA','HB_WB'];fusion_outputs={};raw_metrics=[];class_metrics=[];fused_metrics=[];fused_class=[];focus=[]
for key in order:
    scores=z[key];m=evaluate(scores,y)['metrics']['softmax']
    raw_metrics.append(dict(cell=key,N=122,correct=int((scores.argmax(1)==y).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
    for c,name in enumerate(CLASS_NAMES):class_metrics.append(dict(cell=key,class_name=name,N=m['class_support'][c],correct=m['confusion_matrix'][c][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
    for tag,route in [('RA',A['route']),('RB',B['route'])]:
        out=fusion(A['CFP'],scores,route);fk=key+'_'+tag;fusion_outputs[fk]=out
        pr=out.argmax(1);fm=evaluate(out,y)['metrics']['softmax']
        fused_metrics.append(dict(cell=key,fixed_route=tag,N=122,correct=int((pr==y).sum()),**{k:fm[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},corrected_vs_actualA=int(((predA!=y)&(pr==y)).sum()),new_errors_vs_actualA=int(((predA==y)&(pr!=y)).sum()),retained_of_7_actual_corrections=int((gain&(pr==y)).sum()),still_wrong_of_11_actual_new_errors=int((harm&(pr!=y)).sum()),restored_of_11_actual_new_errors=int((harm&(pr==y)).sum())))
        for c,name in enumerate(CLASS_NAMES):fused_class.append(dict(cell=key,fixed_route=tag,class_name=name,N=fm['class_support'][c],correct=fm['confusion_matrix'][c][c],Precision=fm['class_precision'][c],Recall=fm['recall'][c],F1=fm['class_F1'][c],AP=fm['class_AP'][c],AUC=fm['class_AUC'][c],confusion_row=json.dumps(fm['confusion_matrix'][c])))
        focus.append(dict(cell=key,fixed_route=tag,wrong_of_9_actual_wet_new_errors=int((harm&(y==3)&(pr!=y)).sum()),retained_of_2_actual_dry_corrections=int((gain&(y==1)&(pr==y)).sum()),retained_of_2_actual_PCV_corrections=int((gain&(y==2)&(pr==y)).sum()),retained_of_3_actual_wet_corrections=int((gain&(y==3)&(pr==y)).sum()),all_wet_correct=int(((y==3)&(pr==y)).sum())))
assert np.array_equal(fusion_outputs['HA_WA_RA'],A['fused'])
assert np.array_equal(fusion_outputs['HB_WB_RB'],B['fused'])

rows=[];parts=[]
for i,rid in enumerate(z['ids']):
    c=int(y[i]);comp=int(predB[i]) if predB[i]!=c else int(predA[i]) if predA[i]!=c else int(np.where(np.arange(4)==c,-np.inf,B['fused'][i]).argmax())
    ha=A['OCT_CLS'][i].astype(np.float64);hb=B['OCT_CLS'][i].astype(np.float64)
    # Difference subtraction is explicitly promoted before arithmetic.
    wa=w['A_weight'][c].astype(float)-w['A_weight'][comp].astype(float)
    wb=w['B_weight'][c].astype(float)-w['B_weight'][comp].astype(float)
    bias=float(w['B_bias'][c])-float(w['B_bias'][comp])-float(w['A_bias'][c])+float(w['A_bias'][comp])
    head=float((wb-wa)@((ha+hb)*.5))+bias
    feature=float(((wa+wb)*.5)@(hb-ha))
    observed=float(B['OCT'][i,c])-float(B['OCT'][i,comp])-float(A['OCT'][i,c])+float(A['OCT'][i,comp])
    row=dict(record_id=str(rid),true_class=CLASS_NAMES[c],OCT_count=int(A['OCT_counts'][i]),category='corrected' if gain[i] else 'new_error' if harm[i] else 'both_correct' if predA[i]==c else 'both_wrong',actualA_prediction=CLASS_NAMES[predA[i]],actualB_prediction=CLASS_NAMES[predB[i]],competitor_class=CLASS_NAMES[comp])
    for key in order:row[key+'_OCT_prediction']=CLASS_NAMES[z[key][i].argmax()]
    for fk,out in fusion_outputs.items():row[fk+'_prediction']=CLASS_NAMES[out[i].argmax()]
    row.update(head_component_float64=head,feature_component_float64=feature,observed_OCT_margin_shift=observed,native_BF16_linear_rounding_residual=observed-head-feature)
    rows.append(row)
    parts.append(dict(record_id=str(rid),true_class=CLASS_NAMES[c],category=row['category'],competitor=CLASS_NAMES[comp],head_component_float64=head,feature_component_float64=feature,observed_OCT_margin_shift=observed,native_rounding_residual=observed-head-feature))

cs('四格OCT分支完整指标.csv',raw_metrics);cs('四格OCT逐类指标.csv',class_metrics)
cs('固定路由下四格融合指标.csv',fused_metrics);cs('固定路由下四格逐类指标.csv',fused_class)
cs('7例纠错与11例新增错误保护核对.csv',focus);cs('全部122例交叉读出.csv',rows)
cs('18例变化样本交叉读出.csv',[r for r in rows if r['category'] in ['corrected','new_error']]);cs('分类头与特征边际分解.csv',parts)
with (HERE/'offline_fused_readouts.npz').open('xb') as f:np.savez_compressed(f,ids=z['ids'],labels=y,**fusion_outputs)
part_summary={}
for category in ['corrected','new_error']:
    sub=[r for r in parts if r['category']==category]
    part_summary[category]=dict(N=len(sub),negative_head_component=sum(r['head_component_float64']<0 for r in sub),negative_feature_component=sum(r['feature_component_float64']<0 for r in sub),abs_head_exceeds_abs_feature=sum(abs(r['head_component_float64'])>abs(r['feature_component_float64']) for r in sub),max_rounding_residual=max(abs(r['native_rounding_residual']) for r in sub))
result=dict(status='COMPLETE_DIAGONAL_REPLAY_AND_CROSSED_READOUT',raw_metrics=raw_metrics,raw_per_class=class_metrics,fused_metrics=fused_metrics,focus_protection=focus,margin_summary=part_summary,
            limits='fixed cached readouts, not a validated deployable model or independent generalization; one seed, reused heldout122',optimizer_created=False,updates=0,EI_or_backbone_forward=False,Test=False)
save('analysis_summary.json',result)
print(json.dumps(result,ensure_ascii=False))
