"""Only saved-array arithmetic. No model or torch import."""
from pathlib import Path
import json,csv,hashlib,time,sys
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,average_precision_score,roc_auc_score,confusion_matrix
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(n,rows):
    if not rows:return
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def prob(s):
    z=s.astype(np.float64);z=np.exp(z-z.max(1,keepdims=True));return z/z.sum(1,keepdims=True)
def margin(s,y):
    x=s.astype(float).copy();x[np.arange(len(y)),y]=-np.inf
    return s[np.arange(len(y)),y]-x.max(1)
def main():
    t=time.time();done=json.loads((P/'completed.json').read_text());p=json.loads((P/'protocol_locked.json').read_text())
    assert done['state']=='COMPLETE_NO_MSRA_FROZEN_ABC_STOPPED' and done['model_state_before']==done['model_state_after']==p['EI_state_SHA256']
    assert sha(P/'heldout122_no_msra_ABC.npz')==done['output_SHA256']
    assert json.loads((P/'A_gate_passed.json').read_text())['max_logits_difference']==0
    with np.load(P/'heldout122_no_msra_ABC.npz',allow_pickle=False) as a:z={k:a[k] for k in a.files}
    y=z['labels'];counts=z['counts'];N=len(y);assert N==122 and len(set(z['ids']))==N
    assert z['offsets'].shape==(N+1,) and np.array_equal(np.diff(z['offsets']),counts)
    conditions=['A_single','B_mean','C_mean_median'];by={};overall=[];classes=[];per=[];edges=[];group_results=[];group_classes=[];cm={}
    basepred=z['A_single'].argmax(1)
    for key in conditions:
        s=z[key];m=evaluate(s,y)['metrics']['softmax'];pp=prob(s);pred=s.argmax(1);by[key]=m;cm[key]=m['confusion_matrix']
        g=(pred==y)&(basepred!=y);h=(pred!=y)&(basepred==y)
        overall.append(dict(condition=key,N=N,correct=int((pred==y).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},corrected_vs_A=int(g.sum()),new_errors_vs_A=int(h.sum()),prediction_changes_vs_A=int((pred!=basepred).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),PCV_to_wet=int(((y==2)&(pred==3)).sum()),cross_entropy=float(-np.log(pp[np.arange(N),y]).mean())))
        for c,name in enumerate(CLASS_NAMES):
            mask=y==c
            classes.append(dict(condition=key,class_name=name,N=int(mask.sum()),correct=int((pred[mask]==c).sum()),Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],specificity=m['specificity'][c],S2=m['class_S2'][c],corrected_vs_A=int(g[mask].sum()),new_errors_vs_A=int(h[mask].sum()),confusion_matrix_row=json.dumps(m['confusion_matrix'][c])))
    for before,after in [('A_single','B_mean'),('B_mean','C_mean_median'),('A_single','C_mean_median')]:
        a=z[before].argmax(1);b=z[after].argmax(1);ma=by[before];mb=by[after]
        edges.append(dict(before=before,after=after,corrected=int(((a!=y)&(b==y)).sum()),new_errors=int(((a==y)&(b!=y)).sum()),wrong_to_wrong=int(((a!=y)&(b!=y)&(a!=b)).sum()),prediction_changes=int((a!=b).sum()),net_correct=int((b==y).sum()-(a==y).sum()),**{k+'_change_pp':100*(mb[k]-ma[k]) for k in ['mAP','mAUC','F1','accuracy','mS2']}))
    for group,take in [('all',np.ones(N,dtype=bool)),('single_OCT',counts==1),('multi_OCT',counts>1)]:
        yy=y[take];n=len(yy);assert n>0
        for key in conditions:
            ss=z[key][take];pp=prob(ss);pred=ss.argmax(1);bp=basepred[take];present=set(yy.tolist())==set(range(4))
            m=evaluate(ss,yy)['metrics']['softmax'] if present else None
            group_results.append(dict(group=group,condition=key,N=n,class_support=json.dumps(np.bincount(yy,minlength=4).tolist()),correct=int((pred==yy).sum()),accuracy=float((pred==yy).mean()),**{k:m[k] if m else 'NOT_DEFINED_MISSING_CLASS_IN_EXISTING_EVALUATOR' for k in ['mAP','mAUC','mS2','Precision','Recall','F1']},corrected_vs_A=int(((pred==yy)&(bp!=yy)).sum()),new_errors_vs_A=int(((pred!=yy)&(bp==yy)).sum()),prediction_changes_vs_A=int((pred!=bp).sum())))
            pc,rc,fc,support=precision_recall_fscore_support(yy,pred,labels=range(4),average=None,zero_division=0)
            for c,name in enumerate(CLASS_NAMES):
                npos=int((yy==c).sum());nneg=n-npos
                group_classes.append(dict(group=group,condition=key,class_name=name,positive=npos,negative=nneg,Precision=float(pc[c]) if np.any(pred==c) else 'UNDEFINED_NO_PREDICTED_POSITIVE',Recall=float(rc[c]) if npos else 'UNDEFINED_NO_POSITIVE',F1=float(fc[c]) if npos or np.any(pred==c) else 'UNDEFINED_NO_SUPPORT',AP=float(average_precision_score(yy==c,pp[:,c])) if npos and nneg else 'UNDEFINED_MISSING_POSITIVE_OR_NEGATIVE',AUC=float(roc_auc_score(yy==c,pp[:,c])) if npos and nneg else 'UNDEFINED_MISSING_POSITIVE_OR_NEGATIVE'))
    pr={k:prob(z[k]) for k in conditions}
    for i,rid in enumerate(z['ids']):
        row=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(counts[i]))
        for key in conditions:
            pred=z[key].argmax(1);row.update({key+'_prediction':CLASS_NAMES[pred[i]],key+'_correct':bool(pred[i]==y[i]),key+'_true_margin':float(margin(z[key],y)[i]),key+'_true_probability':float(pr[key][i,y[i]])})
            for c,name in enumerate(CLASS_NAMES):row.update({key+'_logit_'+name:float(z[key][i,c]),key+'_p_'+name:float(pr[key][i,c])})
        for before,after in [('A_single','B_mean'),('B_mean','C_mean_median')]:
            a=z[before][i].argmax();b=z[after][i].argmax();row.update({before+'_to_'+after+'_corrected':bool(a!=y[i] and b==y[i]),before+'_to_'+after+'_new_error':bool(a==y[i] and b!=y[i]),before+'_to_'+after+'_changed':bool(a!=b)})
        row.update(A_OCT_route=float(z['A_route'][i,1]),B_C_OCT_route=float(z['B_route'][i,1]),A_OCT_pred=CLASS_NAMES[z['A_OCT'][i].argmax()],B_OCT_pred=CLASS_NAMES[z['B_OCT'][i].argmax()],C_OCT_pred=CLASS_NAMES[z['C_OCT'][i].argmax()],CFP_pred=CLASS_NAMES[z['A_CFP'][i].argmax()])
        per.append(row)
    instance=[]
    for i,rid in enumerate(z['ids']):
        lo,hi=z['offsets'][i:i+2]
        for j in range(lo,hi):
            s=z['OCT_per_view_logits'][j];instance.append(dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],slot=int(j-lo),OCT_path=str(z['OCT_paths'][j]),**{f'logit_{name}':float(s[c]) for c,name in enumerate(CLASS_NAMES)}))
    # Deterministic independent checks against counts and confusion, not a new fit.
    assert all(sum(map(sum,cm[k]))==122 for k in cm)
    single=counts==1
    assert np.array_equal(z['A_single'][single],z['B_mean'][single]) and np.array_equal(z['B_mean'][single],z['C_mean_median'][single])
    assert np.array_equal(z['B_OCT'][counts<=2],z['C_OCT'][counts<=2])
    assert np.array_equal(z['A_CFP'],z['B_CFP']) and np.array_equal(z['A_CFP_CLS'],z['B_CFP_CLS'])
    write('三组完整指标.csv',overall);write('逐类指标与混淆矩阵.csv',classes);write('逐阶段纠错与损害.csv',edges);write('单图与多图分组指标.csv',group_results);write('分组逐类指标.csv',group_classes);write('逐记录预测变化.csv',per);write('逐图OCT分类分数.csv',instance)
    changed=[row for row in per if row['A_single_to_B_mean_changed'] or row['B_mean_to_C_mean_median_changed']]
    if changed:write('发生类别变化的记录.csv',changed)
    save('混淆矩阵.json',cm);save('指标独立核验.json',dict(state='PASS_CPU_SAVED_ARRAY_RECOMPUTATION',all_class_support=np.bincount(y,minlength=4).tolist(),counts_distribution={str(k):int((counts==k).sum()) for k in np.unique(counts)},single_image_bitwise_identity=True,K1_K2_OCT_score_median_identity=True,fixed_CFP_feature_and_scores_exact=True,metric_source=str(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'),metric_source_SHA256=sha(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'),input_SHA256=sha(P/'heldout122_no_msra_ABC.npz'),model_forward=False,training=False,backward=False,Test=False,seconds=time.time()-t))
    print(json.dumps(dict(metrics=overall,class_metrics=classes,edges=edges,groups=group_results,changed_records=changed),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
