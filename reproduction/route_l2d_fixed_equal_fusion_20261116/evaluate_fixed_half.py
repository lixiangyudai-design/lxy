"""One pre-fixed probability mixture. No optimization or model forward."""
from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
from sklearn.metrics import (average_precision_score,roc_auc_score,confusion_matrix,
                            precision_recall_fscore_support,accuracy_score)
from single_label_metrics import evaluate,CLASS_NAMES
O=Path(__file__).resolve().parent;B=O.parent;START=time.perf_counter();READS={};PINS={}
P=B/'route_l2d_candidate_conditioned_screen_20261115';H=B/'route_module3_closeout_validation_20261114'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);s=sha(p)
    if p in READS:assert READS[p]==s
    READS[p]=s;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
for folder in [P,H]:
    for line in reg(folder/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        s,p=line.split('  ',1);PINS[str(Path(p).resolve())]=s
def checked(p):
    p=reg(p);assert sha(p)==PINS[str(p.resolve())],p;return p
def load(p):
    with np.load(checked(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def softmax(logits):
    x=logits.astype(np.float64);p=np.exp(x-x.max(1,keepdims=True));return p/p.sum(1,keepdims=True)

def evaluate_probabilities(p,y):
    # Same confusion-based formulas as pinned single_label_metrics.py.
    # Ranking is DIRECTLY evaluated on p, never softmax(p) or a transformed score.
    assert p.shape==(len(y),4) and np.isfinite(p).all() and (p>=0).all()
    assert np.allclose(p.sum(1),1,rtol=0,atol=1e-14)
    pred=p.argmax(1);cm=confusion_matrix(y,pred,labels=[0,1,2,3]);tp=cm.diagonal().astype(float)
    recall=tp/cm.sum(1);tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp
    specificity=tn/(cm.sum()-cm.sum(1))
    s2=np.divide(2*recall*specificity,recall+specificity,out=np.zeros(4),where=recall+specificity>0)
    precision,r,f1,support=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],average=None,zero_division=0)
    ap=[float(average_precision_score(y==k,p[:,k])) for k in range(4)]
    auc=[float(roc_auc_score(y==k,p[:,k])) for k in range(4)]
    return dict(mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),mS2=float(s2.mean()),Precision=float(precision.mean()),
        Recall=float(r.mean()),F1=float(f1.mean()),accuracy=float(accuracy_score(y,pred)),
        confusion_matrix=cm.tolist(),recall=recall.tolist(),specificity=specificity.tolist(),class_S2=s2.tolist(),
        class_precision=precision.tolist(),class_F1=f1.tolist(),class_support=support.tolist(),class_AP=ap,class_AUC=auc)

def independent_ranking(p,y):
    aps=[];aucs=[]
    for k in range(4):
        yy=y==k;s=p[:,k];order=np.argsort(-s,kind='stable');s=s[order];yy=yy[order]
        ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
        tp=np.cumsum(yy)[ends];fp=ends+1-tp
        aps.append(float(np.sum(np.diff(np.r_[0.,tp/yy.sum()])*tp/(tp+fp))))
        positive=p[y==k,k];negative=p[y!=k,k]
        pair=positive[:,None]-negative[None,:]
        aucs.append(float(((pair>0).sum()+.5*(pair==0).sum())/pair.size))
    return aps,aucs

assert sha(O/'single_label_metrics.py')=='8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'
reg(O/'single_label_metrics.py')
checked(P/'execution_protocol.json');checked(P/'run/completed.json');checked(P/'run/comparison_metrics.csv')
checked(P/'run/R2_terminal0200.pt') # Hash only, never load/execute weights.
protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    authorization='User continued the explicitly proposed fixed equal-probability control on current action pair',
    fixed_lambda=.5,formula='p_half=0.5*softmax(anchor_logits)+0.5*softmax(candidate_logits)',
    current_actions=['PROTECTED_ANCHOR','SCORES_PLUS_CLS_RAW'],
    class_order=list(CLASS_NAMES),subsets=['fit488','internal122'],
    normalization='Each cached logits vector softmax once inFP64; fused probabilities directly scored, never softmax again',
    metrics='Pinned confusion-based formulas reproduced in probability entrypoint; AP/AUC directly on probabilities; endpoints checked against pinned helper',
    independent_checks='Tie-group AP and positive-negative-pair AUC; same-ID labels and source logits pinned',
    no_weight_search=True,no_training=True,no_model_forward=True,no_new_threshold=True,
    no_Test=True,no_DEV79=True,no_GPU=True,no_auto_followup=True,
    decision='Compare all metrics/class recalls/trades; not an automatic replacement or independent novelty/generalization proof',
    script_SHA256=sha(__file__))
wj('protocol.json',protocol)
metrics=[];classes=[];samples=[];pairs=[];reviews={};max_error=0.
oldmetrics=rc(P/'run/comparison_metrics.csv')
for subset,n in [('fit488',488),('internal122',122)]:
    z=load(P/f'run/{subset}_predictions.npz');h=load(H/f'completion/{subset}_terminal_predictions.npz')
    assert np.array_equal(z['record_ids'],h['record_ids']) and np.array_equal(z['labels'],h['labels'])
    assert len(z['record_ids'])==n and len(set(z['record_ids']))==n
    y=z['labels'];ids=z['record_ids']
    arr=dict(TWO_MODULE_BASELINE=h['BASELINE_logits'],ANCHOR=z['anchor_logits'],CANDIDATE=z['candidate_logits'],R2=z['R2_logits'])
    probs={name:softmax(a) for name,a in arr.items()}
    probs['HALF_FUSION']=.5*probs['ANCHOR']+.5*probs['CANDIDATE']
    assert np.allclose(probs['HALF_FUSION'].sum(1),1,rtol=0,atol=1e-14)
    mm={}
    for name,p in probs.items():
        m=evaluate_probabilities(p,y);mm[name]=m
        if name!='HALF_FUSION':
            expected=evaluate(arr[name],y)['metrics']['softmax']
            for key in m:
                assert np.allclose(np.asarray(m[key]),np.asarray(expected[key]),rtol=0,atol=1e-14),key
            lookup={'TWO_MODULE_BASELINE':'BASELINE_TWO_MODULE_REFERENCE','ANCHOR':'PROTECTED_ANCHOR','CANDIDATE':'FIXED_RAW_PROPOSAL','R2':'R2'}
            row=next(q for q in oldmetrics if q['subset']==subset and q['model']==lookup[name])
            assert all(m[k]==float(row[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])
        ap,auc=independent_ranking(p,y)
        err=max(np.max(np.abs(np.array(ap)-m['class_AP'])),np.max(np.abs(np.array(auc)-m['class_AUC'])))
        max_error=max(max_error,float(err));assert err<=1e-14
        pred=p.argmax(1);anchor=probs['ANCHOR'].argmax(1);r2=probs['R2'].argmax(1)
        metrics.append(dict(subset=subset,model=name,correct=int((pred==y).sum()),
            **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
            corrected_vs_anchor=int(((anchor!=y)&(pred==y)).sum()),new_errors_vs_anchor=int(((anchor==y)&(pred!=y)).sum()),
            corrected_vs_R2=int(((r2!=y)&(pred==y)).sum()),new_errors_vs_R2=int(((r2==y)&(pred!=y)).sum()),
            dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum())))
        for k,cn in enumerate(CLASS_NAMES):classes.append(dict(subset=subset,model=name,class_name=cn,n=m['class_support'][k],
            AP=m['class_AP'][k],AUC=m['class_AUC'][k],Precision=m['class_precision'][k],Recall=m['recall'][k],F1=m['class_F1'][k],
            confusion_matrix_row=json.dumps(m['confusion_matrix'][k])))
    for ref,new in [('ANCHOR','HALF_FUSION'),('R2','HALF_FUSION'),('HALF_FUSION','R2')]:
        a=probs[ref].argmax(1);b=probs[new].argmax(1)
        pairs.append(dict(subset=subset,reference=ref,comparison=new,corrected=int(((a!=y)&(b==y)).sum()),
            new_errors=int(((a==y)&(b!=y)).sum()),mAP_delta=mm[new]['mAP']-mm[ref]['mAP'],
            mAUC_delta=mm[new]['mAUC']-mm[ref]['mAUC'],F1_delta=mm[new]['F1']-mm[ref]['F1']))
    for i,rid in enumerate(ids):
        row=dict(subset=subset,record_id=str(rid),true_class=CLASS_NAMES[y[i]])
        for name,p in probs.items():
            row[name+'_pred']=CLASS_NAMES[p[i].argmax()]
            for k,cn in enumerate(CLASS_NAMES):row[name+'_prob_'+cn]=float(p[i,k])
        samples.append(row)
    with (O/f'{subset}_probabilities.npz').open('xb') as f:np.savez_compressed(f,record_ids=ids,labels=y,**{name+'_probabilities':p for name,p in probs.items()})
    reviews[subset]=dict(records=n,IDs_labels_aligned=True,source_logits_shape=[n,4],endpoints_reproduce=True,
        fused_probabilities_nonnegative=True,row_sums_one=True,probability_softmax_reapplied=False)
wc('metrics_comparison.csv',metrics);wc('per_class_metrics.csv',classes);wc('per_record_probabilities.csv',samples);wc('pairwise_contrasts.csv',pairs)
wj('review_receipt.json',dict(state='PASS_FIXED_HALF_PROBABILITY_EVALUATION',subsets=reviews,
    endpoint_probability_entrypoint_matches_pinned_function=True,independent_AP_AUC_max_error=max_error,
    actual_lambda_values=[.5],trained_parameters=0,updates=0,original_model_forward=0,
    no_independent_generalization_claim=True,no_auto_followup=True))
for p,h in READS.items():assert sha(p)==h,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READS.items()])
wj('execution_log.json',dict(command=f'D:/python/python.exe {__file__}',completed_utc=datetime.now(timezone.utc).isoformat(),
    elapsed_seconds=time.perf_counter()-START,inputs_read=[str(p) for p in READS],updates=0,optimizer=0,
    model_forward=0,Test=False,DEV79=False,GPU=False,no_auto_followup=True))
print(json.dumps(dict(internal_results=[r for r in metrics if r['subset']=='internal122'],
    pairwise=pairs,independent_error=max_error),ensure_ascii=True,indent=2))
