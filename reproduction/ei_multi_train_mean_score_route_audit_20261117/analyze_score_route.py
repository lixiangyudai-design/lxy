"""Fixed cached-score attribution. No model forward, optimization or Test."""
from pathlib import Path
import os,sys,json,csv,hashlib,time
os.environ['CUDA_VISIBLE_DEVICES']=''
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
import numpy as np
import torch
from single_label_metrics import evaluate,CLASS_NAMES

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,rows):
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def replay(scores,route):
    with torch.inference_mode():
        s=torch.from_numpy(np.ascontiguousarray(scores)).to(dtype=torch.bfloat16,device='cpu')
        r=torch.from_numpy(np.ascontiguousarray(route)).to(dtype=torch.bfloat16,device='cpu')
        return (s*r[:,:,None]).sum(1).float().numpy()


started=time.monotonic();torch.set_num_threads(2)
p=read(HERE/'protocol_locked.json')
for n,h in p['input_SHA256'].items():assert sha(ROOT/n)==h,n
parent=ROOT/'reproduction/ei_full_single_multi_cross_eval_20261117'
manifest=read(parent/'remote_output_manifest.json')
A=load(parent/'verified_download/S_SINGLE__mean.npz');B=load(parent/'verified_download/M_MEAN__mean.npz')
for name in ['S_SINGLE__mean.npz','M_MEAN__mean.npz']:
    assert sha(parent/'verified_download'/name)==manifest[name]['SHA256']
assert np.array_equal(A['ids'],B['ids']) and np.array_equal(A['labels'],B['labels'])
assert np.array_equal(A['OCT_counts'],B['OCT_counts']) and np.array_equal(A['CFP'],B['CFP'])
y=A['labels'];sa=np.stack([A['CFP'],A['OCT']],1);sb=np.stack([B['CFP'],B['OCT']],1)
ra=A['route'];rb=B['route'];za=replay(sa,ra);zb=replay(sb,rb)
assert np.array_equal(za,A['fused']) and np.array_equal(zb,B['fused']),'STOP_CPU_BF16_FUSION_REPLAY_MISMATCH'
save('native_fusion_replay.json',dict(status='PASS_BITWISE_CPU_BF16_ELEMENTWISE_ONLY',records_each=122,
     max_difference_A=float(abs(za-A['fused']).max()),max_difference_B=float(abs(zb-B['fused']).max()),
     model_forward=False,optimizer_created=False,updates=0))

outputs={'A_scores_A_route':za,'B_scores_A_route':replay(sb,ra),
         'A_scores_B_route':replay(sa,rb),'B_scores_B_route':zb}
metrics=[];classmetrics=[];pred={k:v.argmax(1) for k,v in outputs.items()}
ap=pred['A_scores_A_route'];bp=pred['B_scores_B_route']
gain=(ap!=y)&(bp==y);harm=(ap==y)&(bp!=y);assert (int(gain.sum()),int(harm.sum()))==(7,11)
for key,z in outputs.items():
    m=evaluate(z,y)['metrics']['softmax'];pr=pred[key]
    metrics.append(dict(readout=key,kind='actual_endpoint' if key in ['A_scores_A_route','B_scores_B_route'] else 'offline_arithmetic_hybrid_NOT_A_MODEL',N=122,correct=int((pr==y).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},corrected_vs_A=int(((ap!=y)&(pr==y)).sum()),new_errors_vs_A=int(((ap==y)&(pr!=y)).sum())))
    for c,name in enumerate(CLASS_NAMES):classmetrics.append(dict(readout=key,class_name=name,N=m['class_support'][c],correct=m['confusion_matrix'][c][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
with (HERE/'arithmetic_readouts.npz').open('xb') as f:np.savez_compressed(f,ids=A['ids'],labels=y,OCT_counts=A['OCT_counts'],**outputs)

rows=[]
for i,rid in enumerate(A['ids']):
    c=int(y[i]);competitor=int(bp[i]) if bp[i]!=c else int(ap[i]) if ap[i]!=c else int(np.where(np.arange(4)==c,-np.inf,zb[i]).argmax())
    ma=sa[i,:,c].astype(np.float64)-sa[i,:,competitor].astype(np.float64)
    mb=sb[i,:,c].astype(np.float64)-sb[i,:,competitor].astype(np.float64)
    score=float(((ra[i].astype(float)+rb[i].astype(float))*.5*(mb-ma)).sum())
    route=float(((rb[i].astype(float)-ra[i].astype(float))*(ma+mb)*.5).sum())
    actual=float(zb[i,c])-float(zb[i,competitor])-float(za[i,c])+float(za[i,competitor])
    native_A_margin=float(za[i,c]-za[i,competitor]);native_B_margin=float(zb[i,c]-zb[i,competitor])
    ha=int(pred['B_scores_A_route'][i]);hb=int(pred['A_scores_B_route'][i])
    rows.append(dict(record_id=str(rid),true_class=CLASS_NAMES[c],OCT_count=int(A['OCT_counts'][i]),
        category='corrected' if gain[i] else 'new_error' if harm[i] else 'both_correct' if ap[i]==c else 'both_wrong',
        old_prediction=CLASS_NAMES[ap[i]],new_prediction=CLASS_NAMES[bp[i]],
        new_OCT_old_route_prediction=CLASS_NAMES[ha],old_OCT_new_route_prediction=CLASS_NAMES[hb],
        new_OCT_old_route_correct=bool(ha==c),old_OCT_new_route_correct=bool(hb==c),
        competitor_class=CLASS_NAMES[competitor],old_fused_margin=native_A_margin,new_fused_margin=native_B_margin,
        old_OCT_margin=float(ma[1]),new_OCT_margin=float(mb[1]),CFP_margin=float(ma[0]),
        score_component_float64=score,route_component_float64=route,native_margin_shift=actual,
        native_rounding_residual=actual-score-route,
        old_CFP_weight=float(ra[i,0]),old_OCT_weight=float(ra[i,1]),new_CFP_weight=float(rb[i,0]),new_OCT_weight=float(rb[i,1]),
        CFP_prediction=CLASS_NAMES[A['CFP'][i].argmax()],old_OCT_prediction=CLASS_NAMES[A['OCT'][i].argmax()],new_OCT_prediction=CLASS_NAMES[B['OCT'][i].argmax()],
        old_logits=json.dumps(za[i].tolist()),new_logits=json.dumps(zb[i].tolist()),
        CFP_logits=json.dumps(A['CFP'][i].tolist()),old_OCT_logits=json.dumps(A['OCT'][i].tolist()),new_OCT_logits=json.dumps(B['OCT'][i].tolist())))

classes=[]
for c,name in enumerate(CLASS_NAMES):
    mask=y==c;g=gain&mask;h=harm&mask
    row=dict(class_name=name,N=int(mask.sum()),A_correct=int(((ap==y)&mask).sum()),B_correct=int(((bp==y)&mask).sum()),corrected=int(g.sum()),new_errors=int(h.sum()),
        old_OCT_branch_correct=int(((A['OCT'].argmax(1)==y)&mask).sum()),new_OCT_branch_correct=int(((B['OCT'].argmax(1)==y)&mask).sum()),CFP_branch_correct=int(((A['CFP'].argmax(1)==y)&mask).sum()),
        new_errors_if_only_scores_changed=int((h&(pred['B_scores_A_route']!=y)).sum()),new_errors_if_only_route_changed=int((h&(pred['A_scores_B_route']!=y)).sum()),
        corrected_if_only_scores_changed=int((g&(pred['B_scores_A_route']==y)).sum()),corrected_if_only_route_changed=int((g&(pred['A_scores_B_route']==y)).sum()),
        harmful_OCT_margin_negative_count=sum(r['new_OCT_margin']<r['old_OCT_margin'] for r in rows if r['true_class']==name and r['category']=='new_error'),
        harmful_CFP_correct_count=sum(r['CFP_prediction']==name for r in rows if r['true_class']==name and r['category']=='new_error'))
    classes.append(row)
cs('四种读出完整指标.csv',metrics);cs('四种读出逐类指标.csv',classmetrics)
cs('全部122例分数与路由分解.csv',rows);cs('7例纠错与11例新增错误.csv',[r for r in rows if r['category'] in ['corrected','new_error']]);cs('逐类作用核对.csv',classes)
result=dict(status='COMPLETE_OFFLINE_ATTRIBUTION',native_replay='PASS_BITWISE',actual_A_correct=100,actual_B_correct=96,corrected=7,new_errors=11,
    all_new_errors_with_scores_only_wrong=int((harm&(pred['B_scores_A_route']!=y)).sum()),all_new_errors_with_route_only_wrong=int((harm&(pred['A_scores_B_route']!=y)).sum()),
    all_corrections_with_scores_only_correct=int((gain&(pred['B_scores_A_route']==y)).sum()),all_corrections_with_route_only_correct=int((gain&(pred['A_scores_B_route']==y)).sum()),
    max_native_rounding_residual=max(abs(r['native_rounding_residual']) for r in rows),classwise=classes,readout_metrics=metrics,
    causal_scope='fixed numerical readout substitutions only; not a new deployable model, not historical optimization attribution',
    Test=False,model_forward=False,backward=False,optimizer_created=False,updates=0,seconds=time.monotonic()-started)
for n,h in p['input_SHA256'].items():assert sha(ROOT/n)==h,n
save('analysis_summary.json',result);print(json.dumps(result,ensure_ascii=False))
