"""Six fixed offline probability combinations. No torch/model construction/inference."""
from pathlib import Path
from datetime import datetime
import sys,json,csv,hashlib
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT))
from single_label_probability_metrics import evaluate_probabilities, CLASS_NAMES
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
READS={}
def sha(path):
    path=Path(path);h=hashlib.sha256(path.read_bytes()).hexdigest();READS[str(path)]=h;return h
def load(path):sha(path);return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,data):
    with (P/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

protocol=load(P/'fixed_protocol.json');preflight=load(P/'prediction_preflight.json');prior=load(P/'input_SHA256.json')
assert protocol['lambda_values']==[0,0.10,0.25,0.50,0.75,1.00]
for path,expected in prior.items():assert sha(path)==expected,path
assert sha(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py')==protocol['metrics_source_sha256']
for name in ['run_fixed_fusion.py','single_label_probability_metrics.py','metric_adapter_diff.txt','verified_branch_probabilities.npz']:
    sha(P/name)
archive=np.load(P/'verified_branch_probabilities.npz',allow_pickle=False)
ids=archive['ids'];y=archive['labels'];pe=archive['p_EI'];pd=archive['p_D2']
assert len(ids)==79 and len(set(ids.tolist()))==79 and np.bincount(y,minlength=4).tolist()==[20,20,20,19]
assert list(CLASS_NAMES)==protocol['class_order']
def softmax(z):
    z=z.astype(np.float64);ex=np.exp(z-z.max(1,keepdims=True));return ex/ex.sum(1,keepdims=True)
assert np.array_equal(pe,softmax(archive['EI_logits'])) and np.array_equal(pd,softmax(archive['D2_logits']))
historical=load(ROOT/'reproduction/demo_D2_mechanism_patient_audit_20261023/analysis.json')['metrics']
reproduced={};numeric_keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','class_AP','class_AUC','class_S2','class_precision','class_F1','class_support','recall','specificity','confusion_matrix']
for name,p,logits,oldkey in [('EI_MSRA',pe,archive['EI_logits'],'EI'),('D2_735',pd,archive['D2_logits'],'D2')]:
    metrics=evaluate_probabilities(p,y)['metrics']['softmax']
    current_original=evaluate(logits,y)['metrics']['softmax']
    errors={}
    for key in numeric_keys:
        arr=np.asarray(metrics[key]);ref=np.asarray(historical[oldkey][key])
        assert np.allclose(arr,ref,rtol=0,atol=1e-12),(name,key)
        assert np.allclose(arr,np.asarray(current_original[key]),rtol=0,atol=1e-12),(name,key)
        assert np.allclose(arr,np.asarray(preflight['baseline_metrics'][name][key]),rtol=0,atol=1e-12),(name,key)
        errors[key]=float(np.abs(arr-ref).max())
    reproduced[name]=dict(metrics=metrics,max_abs_errors_vs_historical=errors,correct=int((p.argmax(1)==y).sum()))
assert reproduced['EI_MSRA']['correct']==67 and reproduced['D2_735']['correct']==65
save('端点复现及对齐核验.json',dict(state='passed_before_fusion',time=datetime.now().astimezone().isoformat(),
    input_kind='logits in original caches, float64 probabilities in verified_branch_probabilities.npz',
    sample_ID_order_exact=True,label_order_exact=True,class_order=list(CLASS_NAMES),samples=79,
    endpoints=reproduced,D2_checkpoint_sha256=preflight['D2_checkpoint_sha256'],
    EI_checkpoint_provenance_limit=preflight['baseline_provenance_limit'],
    no_inference=True,no_training=True,no_Test=True))

pred_e=pe.argmax(1);pred_d=pd.argmax(1);base=reproduced['EI_MSRA']['metrics']
metric_rows=[];class_rows=[];long_samples=[];wide_samples=[];confusions={};allresults={};prob_arrays={}
t=protocol['acceptance']
for i,id_ in enumerate(ids):
    row=dict(ID=str(id_),true_index=int(y[i]),true_class=CLASS_NAMES[int(y[i])],EI_pred=CLASS_NAMES[int(pred_e[i])],D2_pred=CLASS_NAMES[int(pred_d[i])],
        EI_correct=bool(pred_e[i]==y[i]),D2_correct=bool(pred_d[i]==y[i]))
    for c,cl in enumerate(CLASS_NAMES):row['EI_prob_'+cl]=float(pe[i,c]);row['D2_prob_'+cl]=float(pd[i,c])
    wide_samples.append(row)

for weight in protocol['lambda_values']:
    p=(1-weight)*pe+weight*pd
    assert p.shape==(79,4) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    assert np.allclose(p.sum(1),1,atol=1e-14,rtol=0)
    if weight==0:assert np.array_equal(p,pe)
    if weight==1:assert np.array_equal(p,pd)
    pred=p.argmax(1);correct=pred==y;fix=(pred_e!=y)&correct;harm=(pred_e==y)&~correct
    m=evaluate_probabilities(p,y)['metrics']['softmax']
    cm=np.asarray(m['confusion_matrix']);n=int(correct.sum());assert n==int(np.trace(cm))
    assert n==67+int(fix.sum())-int(harm.sum())
    tol=1e-12
    guards=dict(correct_at_least_67=n>=t['min_correct'],mS2=m['mS2']+tol>=t['min_mS2'],
        Macro_F1=m['F1']+tol>=t['min_Macro_F1'],no_amd_recall=m['recall'][0]+tol>=t['min_no_amd_recall'],
        dry_recall=m['recall'][1]+tol>=t['min_dry_recall'],PCV_recall=m['recall'][2]+tol>=t['min_PCV_recall'],
        wet_recall=m['recall'][3]+tol>=t['min_wet_recall'])
    passes=all(guards.values());candidate=0<weight<1 and passes
    row={'lambda':weight,'EI_weight':1-weight,'D2_weight':weight,
        **{k+'_percent':100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
        'correct':n,'EI_errors_corrected':int(fix.sum()),'new_errors_vs_EI':int(harm.sum()),'net_correct_gain':n-67,
        'prediction_changes_vs_EI':int((pred!=pred_e).sum()),'changed_but_both_wrong_vs_EI':int(((pred!=pred_e)&(pred_e!=y)&~correct).sum()),
        'dry_to_wet':int(cm[1,3]),'PCV_to_wet':int(cm[2,3]),
        **{cl+'_recall_percent':100*m['recall'][c] for c,cl in enumerate(CLASS_NAMES)},
        **{k+'_delta_pp_vs_EI':100*(m[k]-base[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
        **{'pass_'+k:v for k,v in guards.items()},'all_protection_pass':passes,'eligible_intermediate_candidate':candidate,
        'failed_protections':';'.join(k for k,v in guards.items() if not v)}
    metric_rows.append(row);tag=f'{weight:.2f}';confusions[tag]=dict(class_order=list(CLASS_NAMES),rows='true',columns='predicted',matrix=cm.tolist())
    for c,cl in enumerate(CLASS_NAMES):
        class_rows.append(dict(lambda_value=weight,class_name=cl,support=int(m['class_support'][c]),
            Precision_percent=100*m['class_precision'][c],Recall_percent=100*m['recall'][c],F1_percent=100*m['class_F1'][c],
            AP_percent=100*m['class_AP'][c],AUC_percent=100*m['class_AUC'][c]))
    for i,id_ in enumerate(ids):
        sr=dict(lambda_value=weight,ID=str(id_),true_index=int(y[i]),true_class=CLASS_NAMES[int(y[i])],
            EI_pred=CLASS_NAMES[int(pred_e[i])],D2_pred=CLASS_NAMES[int(pred_d[i])],fusion_pred=CLASS_NAMES[int(pred[i])],
            EI_correct=bool(pred_e[i]==y[i]),D2_correct=bool(pred_d[i]==y[i]),fusion_correct=bool(correct[i]),
            corrects_EI_error=bool(fix[i]),new_error_vs_EI=bool(harm[i]),prediction_changed_vs_EI=bool(pred[i]!=pred_e[i]),
            probability_changed_without_prediction_change=bool(pred[i]==pred_e[i] and not np.array_equal(p[i],pe[i])),
            corrects_D2_error=bool(pred_d[i]!=y[i] and correct[i]),new_error_vs_D2=bool(pred_d[i]==y[i] and not correct[i]))
        for c,cl in enumerate(CLASS_NAMES):sr['EI_prob_'+cl]=float(pe[i,c]);sr['D2_prob_'+cl]=float(pd[i,c]);sr['fusion_prob_'+cl]=float(p[i,c])
        long_samples.append(sr)
        wide_samples[i]['fusion_'+tag+'_pred']=CLASS_NAMES[int(pred[i])]
        wide_samples[i]['fusion_'+tag+'_correct']=bool(correct[i])
        wide_samples[i]['fusion_'+tag+'_corrects_EI']=bool(fix[i])
        wide_samples[i]['fusion_'+tag+'_new_error']=bool(harm[i])
    prob_arrays['p_lambda_'+tag]=p
    allresults[tag]=dict(metrics=m,guards=guards,correct=n,corrected_vs_EI=int(fix.sum()),new_errors_vs_EI=int(harm.sum()),candidate=candidate)

assert len(metric_rows)==6 and len(long_samples)==474 and len(wide_samples)==79 and len(class_rows)==24
save('全部融合结果.json',allresults);save('各权重混淆矩阵.json',confusions)
csvsave('六个固定权重完整指标.csv',metric_rows);csvsave('各权重逐类指标.csv',class_rows)
csvsave('79例逐样本预测与纠错.csv',wide_samples);csvsave('逐样本各权重概率与变化_474行.csv',long_samples)
np.savez_compressed(P/'fixed_fusion_probabilities.npz',ids=ids,labels=y,**prob_arrays)
accepted=[r['lambda'] for r in metric_rows if r['eligible_intermediate_candidate']]
save('筛选结论.json',dict(time=datetime.now().astimezone().isoformat(),status='development_candidate_retained' if accepted else 'fixed_probability_fusion_failed_screen',
    accepted_intermediate_lambdas=accepted,all_six_reported=True,additional_weights_evaluated=False,
    independent_generalization_claim=False,stop_after_report=True))
save('fusion_input_SHA256.json',READS)
print(json.dumps({'fixed_weights':protocol['lambda_values'],'accepted':accepted,'rows':metric_rows},ensure_ascii=False,indent=2))
