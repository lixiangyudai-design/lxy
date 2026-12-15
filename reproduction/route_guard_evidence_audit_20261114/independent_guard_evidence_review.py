"""Independent ratio-family and saved prediction audit, no new calibration or training."""
from pathlib import Path
from fractions import Fraction as F
import json,csv,math,hashlib,time
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support
P=Path(__file__).resolve().parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
p=js(P/'protocol.json');r=js(P/'execution_receipt.json');scale=js(P/'train_only_scale_receipt.json');full=js(P/'metrics_full.json')
with mark(P/'scalar_family_interval_diagnostics.csv').open(encoding='utf-8-sig') as q:rows=list(csv.DictReader(q))
split=js(Path(p['sources']['split']))
def interval(f,o,y,g,a):
    L=F(0);U=None;lc=False;uc=False;valid=True
    for k in range(4):
        if k==y:continue
        A=F(float(f[y]))-F(float(f[k]));B=F(float(o[y]))-F(float(o[k]));closed=k>y
        if A==0:
            if B<0 or (B==0 and not closed):valid=False
        elif A>0:
            root=-B/A
            if root>L:L=root;lc=closed
            elif root==L:lc=lc and closed
        else:
            root=-B/A
            if U is None or root<U:U=root;uc=closed
            elif root==U:uc=uc and closed
    valid=valid and (U is None or L<U or (L==U and lc and uc))
    if not valid:return 0.,0.,False,False,False
    rho0=F(float(g[0]))/F(float(g[1]))
    if a==0:
        inside=(rho0>L or (rho0==L and lc)) and (U is None or rho0<U or (rho0==U and uc))
        return (0.,1.,True,True,True) if inside else (0.,0.,False,False,False)
    logf=lambda z:math.log(z.numerator)-math.log(z.denominator)
    q=logf(rho0);lo=((-math.inf if L==0 else logf(L))-q)/a;hi=((math.inf if U is None else logf(U))-q)/a
    if a<0:lo,hi,lc,uc=hi,lo,uc,lc
    if lo<0:lo=0.;lc=True
    if hi>1:hi=1.;uc=True
    return lo,hi,lc,uc,hi>lo or (hi==lo and lc and uc)
max_boundary_error=0.;max_metric_error=0.;comparison={};familyfit=None;critical=None
for subset,ik,idk in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
    idx=np.asarray(split[ik])
    with np.load(mark(Path(p['sources']['cache'])),allow_pickle=False) as z:
        ids=z['ids'][idx];y=z['labels'][idx];f=z['CFP'][0,idx];o=z['corrected'][0,idx];g=z['route'][0,idx];base=z['prediction'][0,idx]
    assert ids.tolist()==split[idk]
    with np.load(mark(P/(subset+'_fixed_calibration_NOT_WEIGHTS.npz')),allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
        bd=z['B_delta'];Is=[interval(f[i],o[i],int(y[i]),g[i],float(bd[i,0])) for i in range(len(ids))]
        subsetrows=[v for v in rows if v['subset']==subset]
        for i,I in enumerate(Is):
            old=subsetrows[i];assert old['record_id']==str(ids[i]) and I[-1]==(old['k_interval_valid']=='True')
            if I[-1]:
                assert I[2]==(old['k_lower_closed']=='True') and I[3]==(old['k_upper_closed']=='True')
                err=max(abs(I[0]-float(old['k_lower'])),abs(I[1]-float(old['k_upper'])));max_boundary_error=max(max_boundary_error,err);assert err<3e-12
        keep=base.argmax(1)==y
        if subset=='fit488':
            limit=min(Is[i][1] for i in np.where(keep)[0]);ec=all(Is[i][3] for i in np.where(keep)[0] if Is[i][1]==limit)
            k=1. if limit==1 and ec else .99*limit
            assert abs(limit-scale['fit_safe_upper'])<1e-12 and abs(k-scale['kappa'])<1e-12
            familyfit=dict(upper=limit,upper_closed=ec,chosen_k=k)
        for method,ref in full[subset].items():
            logits=z[method+'_logits'].astype(np.float64);prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True);pred=prob.argmax(1)
            cm=np.zeros((4,4),int);np.add.at(cm,(y,pred),1);tp=cm.diagonal().astype(float);support=cm.sum(1);rec=tp/support
            tn=len(y)-cm.sum(0)-support+tp;sp=tn/(len(y)-support);s2=np.divide(2*rec*sp,rec+sp,out=np.zeros(4),where=rec+sp>0)
            pr,re,fi,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],average=None,zero_division=0)
            met=dict(mAP=float(np.mean([average_precision_score(y==j,prob[:,j]) for j in range(4)])),mAUC=float(np.mean([roc_auc_score(y==j,prob[:,j]) for j in range(4)])),mS2=float(s2.mean()),Precision=float(pr.mean()),Recall=float(re.mean()),F1=float(fi.mean()),accuracy=float((pred==y).mean()))
            assert cm.tolist()==ref['confusion_matrix']
            for key,val in met.items():error=abs(val-ref[key]);max_metric_error=max(max_metric_error,error);assert error<1e-12
            st=dict(correct_count=int((pred==y).sum()),corrections=int(((~keep)&(pred==y)).sum()),new_errors=int((keep&(pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()))
            assert st==r['stats'][subset][method]
        cp=z['C_PROTECTED_logits'].argmax(1);bp=z['B_TRAIN_CALIBRATED_logits'].argmax(1)
        comparison[subset]=dict(all_predictions_same=bool(np.array_equal(cp,bp)),changed_record_ids=ids[cp!=bp].tolist())
        if subset=='internal122':
            ci=np.where((~keep)&(cp==y))[0];assert len(ci)==1;i=int(ci[0])
            critical=dict(record_id=str(ids[i]),entry=Is[i][0],fit_guard_upper=familyfit['upper'],entry_below_fit_safe_upper=Is[i][0]<familyfit['upper'],actual_calibrated_prediction=int(bp[i]))
for path,h in r['source_SHA256'].items():assert sha(Path(path))==h
out=dict(state='PASS_INDEPENDENT_RATIO_FAMILY_AND_METRIC_REVIEW',source_SHA256=READS,fit_safe_family_recomputed=familyfit,case_diagnostic=critical,C_vs_train_calibrated=comparison,max_interval_boundary_difference=max_boundary_error,max_metric_difference=max_metric_error,model_forward_calls=0,gradient_calls=0,training_updates=0,extra_chosen_scales=0,DEV79=False,Test=False,elapsed_seconds=time.monotonic()-START)
with (P/'independent_review_receipt.json').open('x',encoding='utf-8') as q:json.dump(out,q,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({k:v for k,v in out.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))
