"""Saved-weight decomposition, fixed component removal, no model forward or fitting."""
from pathlib import Path
import json,csv,hashlib,datetime,sys,shutil
import numpy as np
import torch
P=Path(__file__).resolve().parent;R=P.parent;S=R/'route_score_cls_matched_screen_20261115';PREP=R/'route_score_cls_matched_preparation_20261115';READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def prepare():
    old=read(S/'protocol.json');done=read(S/'run/completed.json');v=read(S/'review/independent_review_receipt.json');assert v['state']=='PASS_MATCHED_ENDPOINT_AND_GATE_REVIEW'
    files=[S/'protocol.json',S/'run/completed.json',S/'review/independent_review_receipt.json',S/'run/SCORES_PLUS_CLS/terminal_raw.pt',PREP/'protocol.json',Path(old['input']),Path(old['preprocessing']),R/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz']
    files += [S/'run'/f'{sub}_predictions.npz' for sub in ['fit488','internal122']]
    for p,h in done['source_SHA256'].items():assert sha(Path(p))==h,p
    metric=S/'single_label_metrics.py';files.append(metric);shutil.copyfile(metric,P/'single_label_metrics.py')
    save(P/'protocol.json',dict(state='FIXED_SAVED_WEIGHT_DECOMPOSITION_NO_TRAINING',fixed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256={str(p):sha(p) for p in files},script_SHA256=sha(Path(__file__)),metric_SHA256=sha(P/'single_label_metrics.py'),prepared_input=old['input'],preprocessing=old['preprocessing'],paired_CLS=str(R/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz'),checkpoint=str(S/'run/SCORES_PLUS_CLS/terminal_raw.pt'),decomposition='delta=bias_eff + (w/aug_scale)*z_score + (w/aug_scale)*z_CLS + native_FP32_roundoff',interventions=['FULL_SAVED','REMOVE_CLS_TERM','REMOVE_SCORE_TERM'],scale='Use only existing raw1 and saved safe k; do not refit/select k for components',source_checks=dict(delta_reconstruction_max_error=1e-5,full_route_logit_reconstruction_max_error=1e-6,full_prediction_classes_exact=True),local_diagnostic='True-class versus anchor strongest wrong competitor margin at anchor, derivative with respect to route-logit residual times each component; retrospective first-order only',no_candidate_promotion=True,no_updates=True,no_original_or_head_forward=True,no_threshold_search=True,no_DEV79=True,no_Test=True,no_auto_followup=True))
    print('PROTOCOL_FIXED_SAVED_WEIGHTS_ONLY')
def route_readout(g,delta,f,o):
    gg=g.astype(np.float64);z=np.log(gg);z[:,0]+=delta;z-=z.max(1,keepdims=True);r=np.exp(z);r=r/r.sum(1,keepdims=True)*gg.sum(1,keepdims=True);r=r.astype(np.float32)
    return r,(np.stack((f,o),1)*r[:,:,None]).sum(1,dtype=np.float32)
def analyze():
    from single_label_metrics import evaluate
    c=read(P/'protocol.json');assert sha(Path(__file__))==c['script_SHA256'];assert sha(P/'single_label_metrics.py')==c['metric_SHA256']
    for p,h in c['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    d=load(Path(c['prepared_input']));prep=load(Path(c['preprocessing']));pair=load(Path(c['paired_CLS']));assert np.array_equal(pair['ids'],d['record_ids']) and np.array_equal(pair['labels'],d['labels'])
    ck=torch.load(mark(Path(c['checkpoint'])),map_location='cpu',weights_only=True);w=ck['state_dict']['output.weight'].numpy().reshape(-1).astype(np.float64);bias=float(ck['state_dict']['output.bias'].numpy()[0]);k=ck['calibration_kappa']
    assert len(w)==8 and np.isfinite(w).all()
    x=np.concatenate((d['CFP_scores']-d['CFP_scores'].mean(1,keepdims=True),d['corrected_OCT_scores']-d['corrected_OCT_scores'].mean(1,keepdims=True),d['original_route']),1).astype(np.float64)
    h=np.concatenate((pair['cfp'],pair['oct_mean']),1).astype(np.float64);zs=(x@prep['score_projection']-prep['score_mean'])/prep['score_scale'];zh=(h@prep['CLS_projection']-prep['CLS_mean'])/prep['CLS_scale']
    coef=w/prep['augmented_scale'];ds=zs@coef;dh=zh@coef;db=bias-float(prep['augmented_mean']@coef)
    assert np.array_equal(((zs+zh-prep['augmented_mean'])/prep['augmented_scale']).astype(np.float32),d['SCORES_PLUS_CLS'])
    out=P/'results';out.mkdir(exist_ok=False);metrics={};overview=[];classes=[];details=[];cases=[];numeric=[];groupstats=[];cancelstats=[]
    for sub,ii in [('fit488',d['fit_indices']),('internal122',d['internal_indices'])]:
        old=load(S/'run'/f'{sub}_predictions.npz');assert np.array_equal(old['record_ids'],d['record_ids'][ii]);y=d['labels'][ii];ids=d['record_ids'][ii];f=d['CFP_scores'][ii];o=d['corrected_OCT_scores'][ii];g=d['anchor_route'][ii];anchor=d['anchor_logits'][ii];basepred=anchor.argmax(1);good=basepred==y
        full=old['SCORES_PLUS_CLS_RAW_delta'][:,0].astype(np.float64);recon=db+ds[ii]+dh[ii];error=full-recon;assert np.max(np.abs(error))<=c['source_checks']['delta_reconstruction_max_error']
        # Every ablation retains the same learned bias and native rounding residual.
        deltas={'FULL_SAVED':full,'REMOVE_CLS_TERM':full-dh[ii],'REMOVE_SCORE_TERM':full-ds[ii]}
        rr,ll=route_readout(g,full,f,o);rerr=float(np.max(np.abs(rr-old['SCORES_PLUS_CLS_RAW_route'])));lerr=float(np.max(np.abs(ll-old['SCORES_PLUS_CLS_RAW_logits'])))
        assert max(rerr,lerr)<=c['source_checks']['full_route_logit_reconstruction_max_error']
        assert np.array_equal(ll.argmax(1),old['SCORES_PLUS_CLS_RAW_logits'].argmax(1))
        numeric.append(dict(subset=sub,max_delta_roundoff=float(np.max(np.abs(error))),raw_route_error=rerr,raw_logit_error=lerr,raw_classes_exact=True))
        # Fixed anchor true-vs-strongest-wrong margin derivative; labels only diagnose.
        comp=anchor.copy().astype(np.float64);comp[np.arange(len(y)),y]=-np.inf;wrong=comp.argmax(1);gf=g[:,0].astype(float);go=g[:,1].astype(float);s=gf+go;wn=gf/s
        derivative=s*wn*(1-wn)*((f[np.arange(len(y)),y]-f[np.arange(len(y)),wrong])-(o[np.arange(len(y)),y]-o[np.arange(len(y)),wrong]))
        es=derivative*ds[ii];eh=derivative*dh[ii];eb=derivative*db
        rawpred=old['SCORES_PLUS_CLS_RAW_logits'].argmax(1)
        for j,rid in enumerate(ids):
            group='RAW_CORRECTION' if not good[j] and rawpred[j]==y[j] else 'RAW_NEW_ERROR' if good[j] and rawpred[j]!=y[j] else 'ANCHOR_WRONG_STILL_WRONG' if not good[j] else 'ANCHOR_CORRECT_RETAINED'
            details.append(dict(subset=sub,record_id=str(rid),label=int(y[j]),group=group,score_term=float(ds[ii[j]]),CLS_term=float(dh[ii[j]]),common_bias=db,native_roundoff=float(error[j]),full_delta=float(full[j]),anchor_strongest_wrong_class=int(wrong[j]),score_local_margin_effect=float(es[j]),CLS_local_margin_effect=float(eh[j]),bias_local_margin_effect=float(eb[j]),CLS_positive_score_negative=bool(eh[j]>0 and es[j]<0),score_positive_CLS_negative=bool(es[j]>0 and eh[j]<0)))
        for gn,mask in [('ANCHOR_WRONG',~good),('ANCHOR_CORRECT',good)]:
            cancelstats.append(dict(subset=sub,group=gn,n=int(mask.sum()),CLS_positive_score_negative=int((mask&(eh>0)&(es<0)).sum()),score_positive_CLS_negative=int((mask&(es>0)&(eh<0)).sum()),both_positive=int((mask&(es>0)&(eh>0)).sum()),both_negative=int((mask&(es<0)&(eh<0)).sum()),mean_CLS_local_margin_effect=float(eh[mask].mean()),mean_score_local_margin_effect=float(es[mask].mean())))
        metrics[sub]={};arrays={'PROTECTED_ANCHOR_logits':anchor}
        for condition,scale in [('RAW',1.),('SAME_SAFE_K',k)]:
            for name,delta in deltas.items():
                _,z=route_readout(g,(delta.astype(np.float32)*np.float32(scale)).astype(np.float64),f,o)
                if name=='FULL_SAVED':
                    saved=old['SCORES_PLUS_CLS_'+('RAW' if condition=='RAW' else 'SAFE')+'_logits'];assert np.array_equal(z.argmax(1),saved.argmax(1));assert np.max(np.abs(z-saved))<=1e-6;z=saved
                pred=z.argmax(1);mt=evaluate(z,y)['metrics']['softmax'];metrics[sub][condition+'/'+name]=mt;arrays[condition+'_'+name+'_logits']=z
                st=dict(correct_count=int((pred==y).sum()),corrections=int(((~good)&(pred==y)).sum()),new_errors=int((good&(pred!=y)).sum()))
                overview.append(dict(subset=sub,scale=condition,condition=name,**{a:mt[a] for a in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st))
                for j in range(4):classes.append(dict(subset=sub,scale=condition,condition=name,class_index=j,support=mt['class_support'][j],Recall=mt['recall'][j],Precision=mt['class_precision'][j],F1=mt['class_F1'][j],AP=mt['class_AP'][j],AUC=mt['class_AUC'][j]))
                for j,rid in enumerate(ids):cases.append(dict(subset=sub,scale=condition,condition=name,record_id=str(rid),label=int(y[j]),anchor_prediction=int(basepred[j]),prediction=int(pred[j]),corrected=bool(not good[j] and pred[j]==y[j]),new_error=bool(good[j] and pred[j]!=y[j])))
        with (out/f'{sub}_fixed_ablation_outputs.npz').open('xb') as q:np.savez_compressed(q,record_ids=ids,labels=y,**arrays)
    tab(out/'component_and_margin_details.csv',details);tab(out/'local_cancellation_summary.csv',cancelstats);tab(out/'fixed_component_ablation_metrics.csv',overview);tab(out/'per_class_metrics.csv',classes);tab(out/'per_sample_changes.csv',cases);save(out/'metrics_full.json',metrics)
    assert all(sha(Path(p))==h for p,h in READS.items())
    save(out/'execution_receipt.json',dict(state='COMPLETE_SAVED_COMPONENT_AUDIT',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256=READS,checkpoint_SHA256=sha(Path(c['checkpoint'])),source_numerical_checks=numeric,same_safe_k=k,k_refitted=False,thresholds_selected=0,training_updates=0,model_instances=0,model_forward=0,checkpoint_loaded_for_tensor_read_only=True,DEV79=False,Test=False,no_candidate_promotion=True,no_followup=True))
    print(json.dumps(dict(state='COMPLETE',numeric=numeric,internal=[r for r in overview if r['subset']=='internal122'],cancellation=cancelstats),ensure_ascii=False,indent=2))
if __name__=='__main__':prepare() if '--prepare' in sys.argv else analyze()
