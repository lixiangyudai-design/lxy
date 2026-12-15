"""One train-only scalar calibration plus retrospective interval evidence, no fitting."""
from pathlib import Path
from fractions import Fraction as F
import csv,json,hashlib,time,math,traceback
import numpy as np
import torch
from scipy.special import expit
from route_residual import apply_route_residual
from single_label_metrics import evaluate
P=Path(__file__).resolve().parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as q:json.dump(v,q,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def weight_interval(f,o,y):
    L=F(0);U=F(1);lc=uc=True;valid=True
    for k in range(4):
        if k==y:continue
        A=F(float(o[y]))-F(float(o[k]));B=F(float(f[y]))-F(float(f[k]))-A;closed=k>y
        if B==0:
            if A<0 or (A==0 and not closed):valid=False
        else:
            root=-A/B
            if B>0:
                if root>L:L=root;lc=closed
                elif root==L:lc=lc and closed
            else:
                if root<U:U=root;uc=closed
                elif root==U:uc=uc and closed
    return L,U,lc,uc,valid and (L<U or (L==U and lc and uc))
def logit(w):
    if w<=0:return -math.inf
    if w>=1:return math.inf
    z=w/(1-w);return math.log(z.numerator)-math.log(z.denominator)
def family_interval(I,g,a):
    L,U,lc,uc,valid=I
    if not valid:return 0.,0.,False,False,False
    w0=F(float(g[0]))/(F(float(g[0]))+F(float(g[1])))
    if a==0:
        inside=(w0>L or (w0==L and lc)) and (w0<U or (w0==U and uc))
        return (0.,1.,True,True,True) if inside else (0.,0.,False,False,False)
    q=math.log(float(g[0]))-math.log(float(g[1]));lo=(logit(L)-q)/a;hi=(logit(U)-q)/a
    if a<0:lo,hi,lc,uc=hi,lo,uc,lc
    if lo<0:lo=0.;lc=True
    if hi>1:hi=1.;uc=True
    return lo,hi,lc,uc,hi>lo or (hi==lo and lc and uc)
def safe_overlap(I,end,ec):
    lo,hi,lc,hc,valid=I
    if not valid:return 'NONE'
    L=max(0.,lo);U=min(end,hi)
    if L<U:return 'POSITIVE_WIDTH'
    if L>U:return 'NONE'
    return 'BOUNDARY_ONLY' if (L>lo or lc) and (U<hi or hc) and (U<end or ec) else 'NONE'
def read_source(s,indices):
    with np.load(mark(Path(s['cache'])),allow_pickle=False) as z:
        assert z['steps'][0]==0
        return [z['ids'][indices].copy(),z['labels'][indices].copy(),z['CFP'][0,indices].copy(),z['corrected'][0,indices].copy(),z['route'][0,indices].copy(),z['prediction'][0,indices].copy()]

def main():
    torch.set_num_threads(4);p=js(P/'protocol.json');s=p['sources']
    for path,h in p['source_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    split=js(Path(s['split']));fit=np.asarray(split['fit_indices'])
    ids,y,f,o,g,base=read_source(s,fit);assert ids.tolist()==split['fit_ids']
    with np.load(mark(Path(s['fit_delta_cache'])),allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']);bd=z['B_COMMON_DIRECTION_delta'].copy()
    old=base.argmax(1);protect=old==y;assert int(protect.sum())==449
    intervals=[family_interval(weight_interval(f[i],o[i],int(y[i])),g[i],float(bd[i,0])) for i in range(len(ids))]
    for i in np.where(protect)[0]:assert intervals[i][-1] and intervals[i][0]==0 and intervals[i][2]
    limit=min(intervals[i][1] for i in np.where(protect)[0]);limiting=[i for i in np.where(protect)[0] if intervals[i][1]==limit]
    end_closed=all(intervals[i][3] for i in limiting)
    kappa=1. if limit==1 and end_closed else .99*limit
    assert 0<=kappa<=1 and np.isfinite(kappa)
    save('train_only_scale_receipt.json',dict(state='SCALE_FIXED_FROM_FIT449_ONLY_BEFORE_INTERNAL_OR_C_OUTPUTS',fit_safe_upper=limit,fit_safe_upper_closed=end_closed,kappa=kappa,interior_fraction=.99,limiting_fit_records=[str(ids[i]) for i in limiting] if limit<1 or not end_closed else [],uses_C=False,uses_internal=False,uses_fit_errors_to_choose_scale=False,no_grid=True))
    allmetrics={};allstats={};rows=[];classrows=[];cases=[];intervalrows=[];critical=[];perturb=[];kernel_calls=0;max_continuous_error=0.
    for subset,indexkey,idkey,deltafile in [('fit488','fit_indices','fit_ids','fit_delta_cache'),('internal122','holdout_indices','holdout_ids','internal_delta_cache')]:
        ids,y,f,o,g,base=read_source(s,np.asarray(split[indexkey]));assert ids.tolist()==split[idkey]
        with np.load(mark(Path(s[deltafile])),allow_pickle=False) as z:
            assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
            bd=z['B_COMMON_DIRECTION_delta'].copy();cd=z['C_COMMON_DIRECTION_PROTECTED_delta'].copy();cachedB=z['B_COMMON_DIRECTION_logits'].copy();cachedC=z['C_COMMON_DIRECTION_PROTECTED_logits'].copy()
        originals=base.argmax(1);keep=originals==y
        methods={'BASELINE':np.zeros_like(bd),'B_FULL':bd,'C_PROTECTED':cd,'B_TRAIN_CALIBRATED':(bd*np.float32(kappa)).astype(np.float32)}
        allmetrics[subset]={};allstats[subset]={};out={};payload=dict(record_ids=ids,labels=y,B_delta=bd,C_delta=cd)
        for name,delta in methods.items():
            with torch.inference_mode():
                route=apply_route_residual(torch.from_numpy(g),torch.from_numpy(delta));logits=(torch.stack((torch.from_numpy(f),torch.from_numpy(o)),1)*route[:,:,None]).sum(1).numpy()
            kernel_calls+=1
            if name=='BASELINE':assert np.array_equal(logits,base)
            if name=='B_FULL':assert np.array_equal(logits,cachedB)
            if name=='C_PROTECTED':assert np.array_equal(logits,cachedC)
            pred=logits.argmax(1);met=evaluate(logits,y)['metrics']['softmax'];allmetrics[subset][name]=met;out[name]=logits
            st=dict(correct_count=int((pred==y).sum()),corrections=int(((~keep)&(pred==y)).sum()),new_errors=int((keep&(pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()))
            allstats[subset][name]=st;rows.append(dict(subset=subset,method=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st,units='metrics0to1'))
            for k,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):classrows.append(dict(subset=subset,method=name,true_class=cn,support=met['class_support'][k],correct=met['confusion_matrix'][k][k],Precision=met['class_precision'][k],Recall=met['recall'][k],F1=met['class_F1'][k],AP=met['class_AP'][k],AUC=met['class_AUC'][k]))
            perturb.append(dict(subset=subset,method=name,delta_RMS=float(np.sqrt(np.mean(delta.astype(np.float64)**2))),delta_max_abs=float(np.max(np.abs(delta))),logit_change_RMS=float(np.sqrt(np.mean((logits.astype(np.float64)-base)**2)))))
            payload[name+'_logits']=logits;payload[name+'_route']=route.numpy()
        if subset=='fit488':assert allstats[subset]['B_TRAIN_CALIBRATED']['new_errors']==0,'Fixed train-calibration numerical guard failed; do not change k'
        gd=g.astype(np.float64);wf=expit(np.log(gd[:,0])-np.log(gd[:,1])+kappa*bd[:,0].astype(np.float64));rr=np.column_stack((wf,1-wf))*gd.sum(1,keepdims=True)
        continuous=f.astype(np.float64)*rr[:,0,None]+o.astype(np.float64)*rr[:,1,None]
        err=float(np.max(np.abs(continuous-out['B_TRAIN_CALIBRATED'])));max_continuous_error=max(max_continuous_error,err);assert err<=p['tolerances']['continuous_vs_FP32_logit']
        assert np.array_equal(continuous.argmax(1),out['B_TRAIN_CALIBRATED'].argmax(1))
        cp=out['C_PROTECTED'].argmax(1);bp=out['B_TRAIN_CALIBRATED'].argmax(1)
        for i in range(len(ids)):
            I=family_interval(weight_interval(f[i],o[i],int(y[i])),g[i],float(bd[i,0]));overlap=safe_overlap(I,limit,end_closed)
            ir=dict(subset=subset,record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(originals[i]),baseline_correct=bool(keep[i]),C_corrected=bool(not keep[i] and cp[i]==y[i]),k_interval_valid=I[-1],k_lower=float(I[0]) if I[-1] else None,k_upper=float(I[1]) if I[-1] else None,k_lower_closed=I[2] if I[-1] else None,k_upper_closed=I[3] if I[-1] else None,overlap_with_fit_safe_family=overlap,note='Retrospective interval, never used to choose k from internal labels')
            intervalrows.append(ir)
            if subset=='internal122' and ir['C_corrected']:critical.append(ir)
            cases.append(dict(subset=subset,record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(originals[i]),C_prediction=int(cp[i]),calibrated_B_prediction=int(bp[i]),C_corrected=ir['C_corrected'],C_new_error=bool(keep[i] and cp[i]!=y[i]),calibrated_B_corrected=bool(not keep[i] and bp[i]==y[i]),calibrated_B_new_error=bool(keep[i] and bp[i]!=y[i])))
        with (P/(subset+'_fixed_calibration_NOT_WEIGHTS.npz')).open('xb') as q:np.savez_compressed(q,**payload)
    table('overall_metrics.csv',rows);table('per_class_metrics.csv',classrows);table('per_sample_comparison.csv',cases);table('scalar_family_interval_diagnostics.csv',intervalrows);table('perturbation_summary.csv',perturb)
    save('metrics_full.json',allmetrics)
    assert all(sha(Path(k))==h for k,h in READS.items())
    result=dict(state='COMPLETE_C_INDEPENDENT_TRAIN_CALIBRATION_AND_FAMILY_AUDIT',source_SHA256=READS,kappa=kappa,fit_safe_family_upper=limit,fit_safe_family_upper_closed=end_closed,limiting_fit_records=[str(ids_) for ids_ in js(P/'train_only_scale_receipt.json')['limiting_fit_records']],stats=allstats,internal_C_correction_family_diagnostics=critical,continuous_vs_FP32_max_logit_error=max_continuous_error,route_kernel_calls=kernel_calls,model_forward_calls=0,gradient_calls=0,training_updates=0,optimizer_instances=0,additional_deployed_scales=0,scale_uses_C=False,scale_uses_internal=False,internal_intervals_retrospective_only=True,DEV79=False,Test=False,independent_generalization_verified=False,elapsed_seconds=time.monotonic()-START)
    save('execution_receipt.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),training_updates=0,automatic_retry=False));raise
