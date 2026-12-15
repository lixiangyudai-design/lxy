"""Single deterministic endpoint rescaling, inference only, no fitting or search."""
from pathlib import Path
import json,csv,hashlib,time,traceback
import numpy as np
import torch
from torch.func import functional_call
from route_residual import RouteConditionedResidual
from single_label_metrics import evaluate
P=Path(__file__).resolve().parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as q:json.dump(v,q,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state_hash(m):return {n:hashlib.sha256(x.detach().numpy().tobytes()).hexdigest() for n,x in m.state_dict().items()}
def vec(state):return np.r_[state['output.weight'].detach().numpy().reshape(-1),state['output.bias'].detach().numpy()].astype(np.float64)

def main():
    torch.set_num_threads(4);p=js(P/'protocol.json');S=Path(p['source_run'])
    for path,h in p['source_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    for name in ['route_residual.py','single_label_metrics.py']:assert sha(mark(P/name))==sha(S/name)
    done=js(S/'run/completed.json')
    states={}
    for name in ['B_COMMON_DIRECTION','C_COMMON_DIRECTION_PROTECTED']:
        path=S/'run'/name/'terminal.pt';ck=torch.load(mark(path),map_location='cpu',weights_only=True)
        assert sha(path)==done['terminals'][name]['checkpoint_SHA256'] and ck['config_SHA256']==done['config_SHA256']
        states[name]=ck['state_dict']
    neutral=RouteConditionedResidual().float().eval();initial={n:v.detach().clone() for n,v in neutral.state_dict().items()};before=state_hash(neutral)
    assert sum(v.numel() for v in initial.values())==97 and np.count_nonzero(vec(initial))==0
    for st in states.values():assert all(torch.equal(st[n],v) for n,v in initial.items() if n.startswith('hidden.'))
    vb=vec(states['B_COMMON_DIRECTION'])-vec(initial);vc=vec(states['C_COMMON_DIRECTION_PROTECTED'])-vec(initial)
    nb=float(np.linalg.norm(vb));nc=float(np.linalg.norm(vc))
    with np.load(mark(Path(p['fit_delta_source'])),allow_pickle=False) as z:
        scale_ids=z['record_ids'].copy()
        db=z['B_COMMON_DIRECTION_delta'].astype(np.float64)
        dc=z['C_COMMON_DIRECTION_PROTECTED_delta'].astype(np.float64)
    assert db.shape==dc.shape==(488,1) and np.isfinite(db).all() and np.isfinite(dc).all()
    rb=float(np.sqrt(np.mean(db**2)));rc=float(np.sqrt(np.mean(dc**2)))
    assert np.isfinite(rb) and rb>0 and np.isfinite(rc)
    kappa=rc/rb;assert np.isfinite(kappa)
    vm=(vec(initial)+kappa*vb).astype(np.float32)
    matched=dict(states['B_COMMON_DIRECTION']);matched['output.weight']=torch.from_numpy(vm[:8][None,:]);matched['output.bias']=torch.from_numpy(vm[8:])
    nm=float(np.linalg.norm(vec(matched)-vec(initial)))
    save('delta_RMS_scale_receipt.json',dict(state='FIT_DELTA_SCALE_FIXED_BEFORE_EVALUATION',fit_B_delta_RMS=rb,fit_C_delta_RMS=rc,kappa=kappa,B_parameter_norm=nb,C_parameter_norm=nc,matched_B_parameter_norm=nm,fit_labels_read_for_scale=False,internal_data_read_for_scale=False,scale_grid=False,scale_fitted=False,checkpoint_saved=False))
    rms_error=None
    split=js(Path(p['split']));methods={'BASELINE':initial,**states,'B_DELTA_RMS_MATCHED_TO_C':matched}
    assert scale_ids.tolist()==split['fit_ids']
    records=[];overall=[];perclass=[];perturb=[];result={};allstats={};forward_calls=0
    for subset,key,idkey in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
        idx=np.asarray(split[key])
        with np.load(mark(Path(p['fit_cache'])),allow_pickle=False) as z:
            assert z['steps'][0]==0
            ids=z['ids'][idx].copy();y=z['labels'][idx].copy();f=torch.from_numpy(z['CFP'][0,idx].copy());o=torch.from_numpy(z['corrected'][0,idx].copy());g=torch.from_numpy(z['route'][0,idx].copy());base=z['prediction'][0,idx].copy()
        assert ids.tolist()==split[idkey]
        result[subset]={};allstats[subset]={};outs={};array=dict(record_ids=ids,labels=y)
        old=base.argmax(1);origcorrect=old==y
        for name,st in methods.items():
            with torch.inference_mode():out=functional_call(neutral,st,(f,o,g),strict=True)
            forward_calls+=1;outs[name]=out
            logits=out['prediction'].numpy();assert np.isfinite(logits).all()
            if name=='BASELINE':assert np.array_equal(logits,base)
            if name in states:
                with np.load(mark(S/'run'/name/(subset+'_predictions.npz')),allow_pickle=False) as z:
                    assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels']) and np.array_equal(logits,z['terminal_logits'])
            met=evaluate(logits,y)['metrics']['softmax'];result[subset][name]=met;pred=logits.argmax(1)
            stat=dict(correct_count=int((pred==y).sum()),corrections=int(((~origcorrect)&(pred==y)).sum()),new_errors=int((origcorrect&(pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()))
            allstats[subset][name]=stat
            overall.append(dict(subset=subset,method=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**stat,units='metrics0to1'))
            for k,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):perclass.append(dict(subset=subset,method=name,true_class=cn,support=met['class_support'][k],correct=met['confusion_matrix'][k][k],Precision=met['class_precision'][k],Recall=met['recall'][k],F1=met['class_F1'][k],AP=met['class_AP'][k],AUC=met['class_AUC'][k]))
            delta=out['delta'].numpy().astype(np.float64);rd=out['route'].numpy().astype(np.float64)-g.numpy().astype(np.float64);ld=logits.astype(np.float64)-base.astype(np.float64)
            if subset=='fit488' and name=='B_COMMON_DIRECTION':assert np.array_equal(delta,db)
            if subset=='fit488' and name=='C_COMMON_DIRECTION_PROTECTED':assert np.array_equal(delta,dc)
            if subset=='fit488' and name=='B_DELTA_RMS_MATCHED_TO_C':
                rms_error=abs(float(np.sqrt(np.mean(delta**2)))-rc)/max(1.,rc)
                assert rms_error<=p['tolerances']['relative_fit_delta_RMS_after_FP32']
            perturb.append(dict(subset=subset,method=name,parameter_L2_from_zero=float(np.linalg.norm(vec(st)-vec(initial))),delta_RMS=float(np.sqrt(np.mean(delta**2))),delta_max_abs=float(np.max(np.abs(delta))),mean_abs_CFP_route_change=float(np.mean(np.abs(rd[:,0]))),logit_change_RMS=float(np.sqrt(np.mean(ld**2))),note='Equal fit deltaRMS does not ensure equal per-record, route or logit change'))
            array[name+'_logits']=logits;array[name+'_route']=out['route'].numpy();array[name+'_delta']=out['delta'].numpy()
        cb=outs['C_COMMON_DIRECTION_PROTECTED']['prediction'].numpy();mb=outs['B_DELTA_RMS_MATCHED_TO_C']['prediction'].numpy();bb=outs['B_COMMON_DIRECTION']['prediction'].numpy()
        for i in range(len(ids)):
            row=dict(subset=subset,record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(old[i]),B_prediction=int(bb[i].argmax()),C_prediction=int(cb[i].argmax()),matched_B_prediction=int(mb[i].argmax()),C_corrected=bool(not origcorrect[i] and cb[i].argmax()==y[i]),C_new_error=bool(origcorrect[i] and cb[i].argmax()!=y[i]),matched_B_corrected=bool(not origcorrect[i] and mb[i].argmax()==y[i]),matched_B_new_error=bool(origcorrect[i] and mb[i].argmax()!=y[i]))
            for k in range(4):row[f'C_logit_{k}']=float(cb[i,k]);row[f'matched_B_logit_{k}']=float(mb[i,k])
            records.append(row)
        with (P/(subset+'_comparison_NOT_WEIGHTS.npz')).open('xb') as q:np.savez_compressed(q,**array)
    safety={}
    for subset in result:
        ms=allstats[subset]['B_DELTA_RMS_MATCHED_TO_C'];cs=allstats[subset]['C_COMMON_DIRECTION_PROTECTED']
        safety[subset]=ms['corrections']>=cs['corrections'] and ms['new_errors']<=cs['new_errors']
    mm=result['internal122']['B_DELTA_RMS_MATCHED_TO_C'];cm=result['internal122']['C_COMMON_DIRECTION_PROTECTED']
    ranking=all(mm[k]>=cm[k] for k in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(mm['recall'],cm['recall']))
    same={subset:all(r['matched_B_prediction']==r['C_prediction'] for r in records if r['subset']==subset) for subset in result}
    save('metrics_full.json',result)
    table('overall_metrics.csv',overall);table('per_class_metrics.csv',perclass);table('perturbation_summary.csv',perturb);table('per_sample_comparison.csv',records)
    changed=[r for r in records if r['matched_B_prediction']!=r['C_prediction']]
    if changed:table('matched_B_vs_C_changed_cases.csv',changed)
    assert state_hash(neutral)==before and all(v.grad is None for v in neutral.parameters()) and all(sha(Path(k))==h for k,h in READS.items())
    receipt=dict(state='COMPLETE_SINGLE_FIT_DELTA_RMS_MATCHED_CONTROL',source_SHA256=READS,kappa=kappa,B_parameter_L2=nb,C_parameter_L2=nc,matched_B_parameter_L2=nm,fit_delta_RMS_relative_error=rms_error,safety_correction_match_by_subset=safety,internal_full_metric_match_or_better=ranking,full_reproduction=all(safety.values()) and ranking,C_and_matched_B_predictions_identical=same,matched_vs_C_changed_records=len(changed),stats=allstats,model_forward_calls=forward_calls,gradient_calls=0,training_updates=0,optimizer_instances=0,additional_scale_candidates=0,checkpoint_saved=False,neutral_state_unchanged=True,DEV79=False,Test=False,independent_generalization_verified=False,elapsed_seconds=time.monotonic()-START)
    save('execution_receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),training_updates=0,automatic_retry=False));raise
