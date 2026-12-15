"""One train-chosen constant; retrospective family analysis is not parameter selection."""
from pathlib import Path
import json,csv,hashlib,math,time,traceback
import numpy as np
import torch
from scipy.special import expit,softmax,logsumexp
from interval_helpers import weight_interval,logit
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
def finite(a):return float(a) if math.isfinite(a) else None
def delta_interval(f,o,y,g):
    L,U,lc,uc,valid=weight_interval(f,o,y)
    if not valid:return 0.,0.,False,False,False
    q=math.log(float(g[0]))-math.log(float(g[1]))
    return logit(L)-q,logit(U)-q,lc,uc,True
def overlap(I,L,U,lc,uc):
    lo,hi,a,b,valid=I
    if not valid:return 'NONE'
    left=max(lo,L);right=min(hi,U)
    if left<right:return 'POSITIVE_WIDTH'
    if left>right or not math.isfinite(left):return 'NONE'
    return 'BOUNDARY_ONLY' if (left>lo or a) and (left>L or lc) and (right<hi or b) and (right<U or uc) else 'NONE'
def read_data(s,idx):
    with np.load(mark(Path(s['cache'])),allow_pickle=False) as z:
        assert z['steps'][0]==0
        return [z['ids'][idx].copy(),z['labels'][idx].copy(),z['CFP'][0,idx].copy(),z['corrected'][0,idx].copy(),z['route'][0,idx].copy(),z['prediction'][0,idx].copy()]

def main():
    torch.set_num_threads(4);p=js(P/'protocol.json');s=p['sources']
    for name,h in p['source_SHA256'].items():assert sha(Path(name))==h;mark(Path(name))
    split=js(Path(s['split']));ids,y,f,o,g,base=read_data(s,np.asarray(split['fit_indices']));assert ids.tolist()==split['fit_ids']
    with mark(Path(s['action_labels'])).open(encoding='utf-8-sig') as q:actions=list(csv.DictReader(q))
    assert [r['record_id'] for r in actions]==ids.tolist()
    protect=base.argmax(1)==y;corr=np.asarray([r['action_label'] in ['INCREASE_CFP','INCREASE_OCT'] for r in actions]);assert protect.sum()==449 and corr.sum()==28
    intervals=[delta_interval(f[i],o[i],int(y[i]),g[i]) for i in range(len(ids))]
    lower=max(intervals[i][0] for i in np.where(protect)[0]);upper=min(intervals[i][1] for i in np.where(protect)[0])
    lc=all(intervals[i][2] for i in np.where(protect)[0] if intervals[i][0]==lower);uc=all(intervals[i][3] for i in np.where(protect)[0] if intervals[i][1]==upper)
    assert (lower<0 or (lower==0 and lc)) and (upper>0 or (upper==0 and uc))
    prob=softmax(base.astype(np.float64),axis=1);err=prob.copy();err[np.arange(len(y)),y]-=1
    gd=g.astype(np.float64);scale=gd.prod(1)/gd.sum(1);derivative=float((scale*(err*(f.astype(np.float64)-o)).sum(1))[corr].mean())
    if abs(derivative)<=p['tolerances']['zero_gradient']:direction='ZERO';value=0.
    elif derivative<0:
        direction='INCREASE_CFP';assert math.isfinite(upper),'Chosen positive safety bound unbounded: stop, no fallback magnitude';value=.99*upper
    else:
        direction='INCREASE_OCT';assert math.isfinite(lower),'Chosen negative safety bound unbounded: stop, no fallback magnitude';value=.99*lower
    save('constant_fixed_before_internal.json',dict(state='CONSTANT_FIXED_FROM_FIT_ONLY',constant=value,direction=direction,fit28_CE_derivative_at_zero=derivative,fit449_safe_delta_lower=finite(lower),fit449_safe_delta_upper=finite(upper),lower_closed=lc,upper_closed=uc,lower_unbounded=math.isinf(lower),upper_unbounded=math.isinf(upper),lower_limiting_ids=[str(ids[i]) for i in np.where(protect)[0] if intervals[i][0]==lower],upper_limiting_ids=[str(ids[i]) for i in np.where(protect)[0] if intervals[i][1]==upper],uses_C=False,uses_internal=False,grid=False))
    old_calibration=js(Path(s['previous_calibration']));old_k=float(old_calibration['kappa'])
    overall=[];classes=[];changes=[];family=[];perturb=[];results={};stats={};diagnostics=[];kernel_calls=0;maxdiff=0.
    for subset,ik,idk,predfile in [('fit488','fit_indices','fit_ids','fit_predictions'),('internal122','holdout_indices','holdout_ids','internal_predictions')]:
        ids,y,f,o,g,base=read_data(s,np.asarray(split[ik]));assert ids.tolist()==split[idk]
        with np.load(mark(Path(s[predfile])),allow_pickle=False) as z:
            assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels']);bd=z['B_delta'].copy();cd=z['C_delta'].copy();cachedCase=z['B_TRAIN_CALIBRATED_logits'].copy();cachedC=z['C_PROTECTED_logits'].copy()
        methods={'BASELINE':np.zeros_like(bd),'CASE_B_TRAIN_CALIBRATED':(bd*np.float32(old_k)).astype(np.float32),'CASE_C_PROTECTED':cd,'GLOBAL_CONSTANT_SAFE':np.full_like(bd,value)}
        results[subset]={};stats[subset]={};outputs={};payload=dict(record_ids=ids,labels=y)
        old=base.argmax(1);keep=old==y
        for name,delta in methods.items():
            with torch.inference_mode():r=apply_route_residual(torch.from_numpy(g),torch.from_numpy(delta));logits=(torch.stack((torch.from_numpy(f),torch.from_numpy(o)),1)*r[:,:,None]).sum(1).numpy()
            kernel_calls+=1
            if name=='BASELINE':assert np.array_equal(logits,base)
            if name=='CASE_B_TRAIN_CALIBRATED':assert np.array_equal(logits,cachedCase)
            if name=='CASE_C_PROTECTED':assert np.array_equal(logits,cachedC)
            met=evaluate(logits,y)['metrics']['softmax'];pred=logits.argmax(1);outputs[name]=logits;results[subset][name]=met
            stat=dict(correct_count=int((pred==y).sum()),corrections=int(((~keep)&(pred==y)).sum()),new_errors=int((keep&(pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()))
            stats[subset][name]=stat;overall.append(dict(subset=subset,method=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**stat,units='metrics0to1'))
            for k,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):classes.append(dict(subset=subset,method=name,true_class=cn,support=met['class_support'][k],correct=met['confusion_matrix'][k][k],Precision=met['class_precision'][k],Recall=met['recall'][k],F1=met['class_F1'][k],AP=met['class_AP'][k],AUC=met['class_AUC'][k]))
            perturb.append(dict(subset=subset,method=name,delta_RMS=float(np.sqrt(np.mean(delta.astype(np.float64)**2))),delta_std=float(np.std(delta.astype(np.float64))),logit_change_RMS=float(np.sqrt(np.mean((logits.astype(np.float64)-base)**2)))))
            payload[name+'_logits']=logits;payload[name+'_route']=r.numpy();payload[name+'_delta']=delta
        if subset=='fit488':assert stats[subset]['GLOBAL_CONSTANT_SAFE']['new_errors']==0,'Chosen constant is not safe inFP32; stop without adjusting'
        q=np.log(g[:,0].astype(np.float64))-np.log(g[:,1].astype(np.float64))+value;w=expit(q);gd=g.astype(np.float64);rr=np.column_stack((w,1-w))*gd.sum(1,keepdims=True)
        ref=f.astype(np.float64)*rr[:,0,None]+o.astype(np.float64)*rr[:,1,None];diff=float(np.max(np.abs(ref-outputs['GLOBAL_CONSTANT_SAFE'])));maxdiff=max(maxdiff,diff);assert diff<=p['tolerances']['continuous_vs_FP32_logits']
        assert np.array_equal(ref.argmax(1),outputs['GLOBAL_CONSTANT_SAFE'].argmax(1))
        cp=outputs['CASE_C_PROTECTED'].argmax(1);bp=outputs['CASE_B_TRAIN_CALIBRATED'].argmax(1);gp=outputs['GLOBAL_CONSTANT_SAFE'].argmax(1)
        for i in range(len(ids)):
            I=delta_interval(f[i],o[i],int(y[i]),g[i]);ov=overlap(I,lower,upper,lc,uc)
            fr=dict(subset=subset,record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(old[i]),baseline_correct=bool(keep[i]),case_C_corrected=bool(not keep[i] and cp[i]==y[i]),case_B_corrected=bool(not keep[i] and bp[i]==y[i]),true_delta_interval_valid=I[-1],delta_lower=finite(I[0]) if I[-1] else None,delta_upper=finite(I[1]) if I[-1] else None,delta_lower_unbounded=bool(I[-1] and math.isinf(I[0])),delta_upper_unbounded=bool(I[-1] and math.isinf(I[1])),lower_closed=I[2] if I[-1] else None,upper_closed=I[3] if I[-1] else None,overlap_with_full_fit_safe_constant_family=ov,note='All constant directions, retrospective only, not another chosen constant')
            family.append(fr)
            if fr['case_C_corrected'] or fr['case_B_corrected']:diagnostics.append(fr)
            changes.append(dict(subset=subset,record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(old[i]),case_C_prediction=int(cp[i]),case_B_prediction=int(bp[i]),constant_prediction=int(gp[i]),case_C_corrected=fr['case_C_corrected'],constant_corrected=bool(not keep[i] and gp[i]==y[i]),constant_new_error=bool(keep[i] and gp[i]!=y[i])))
        if subset=='fit488':
            ce0=float((logsumexp(base[corr].astype(np.float64),1)-base[corr,y[corr]]).mean());cend=outputs['GLOBAL_CONSTANT_SAFE'][corr].astype(np.float64);ce1=float((logsumexp(cend,1)-cend[np.arange(len(cend)),y[corr]]).mean())
        with (P/(subset+'_comparison_NOT_WEIGHTS.npz')).open('xb') as q:np.savez_compressed(q,**payload)
    table('overall_metrics.csv',overall);table('per_class_metrics.csv',classes);table('per_sample_comparison.csv',changes);table('full_constant_family_intervals.csv',family);table('case_dependent_corrections_family_check.csv',diagnostics);table('perturbation_summary.csv',perturb)
    save('metrics_full.json',results)
    possible={subset:sum(fr['subset']==subset and not fr['baseline_correct'] and fr['overlap_with_full_fit_safe_constant_family']!='NONE' for fr in family) for subset in results}
    assert all(sha(Path(k))==h for k,h in READS.items())
    outcome=dict(state='COMPLETE_SINGLE_GLOBAL_CONSTANT_AND_FAMILY_CONTROL',source_SHA256=READS,constant=value,direction=direction,fit_safe_constant_interval=[finite(lower),finite(upper)],fit_safe_lower_closed=lc,fit_safe_upper_closed=uc,fit28_CE_at_zero=ce0,fit28_CE_at_chosen_constant=ce1,stats=stats,records_potentially_correctable_in_full_safe_constant_family=possible,case_dependent_correction_diagnostics=diagnostics,continuous_vs_FP32_max_logit_error=maxdiff,route_kernel_calls=kernel_calls,neural_model_forward_calls=0,gradient_calls=0,training_updates=0,optimizer_instances=0,new_checkpoint_saved=False,global_calibrated_constants=1,additional_selected_constants=0,constant_uses_C=False,constant_uses_internal=False,DEV79=False,Test=False,independent_generalization_verified=False,elapsed_seconds=time.monotonic()-START)
    save('execution_receipt.json',outcome)
    print(json.dumps({k:v for k,v in outcome.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),training_updates=0,automatic_retry=False));raise
