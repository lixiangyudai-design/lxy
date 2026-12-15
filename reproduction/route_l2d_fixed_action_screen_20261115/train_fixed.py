from pathlib import Path
import csv,hashlib,importlib.util,json,time,random,traceback
from datetime import datetime,timezone
import numpy as np
import torch
from torch.nn import functional as F
from selector import FixedActionSelector
from single_label_metrics import evaluate

O=Path(__file__).resolve().parent
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrh(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def wj(p,d):
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(p,rs):
    assert rs
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def zj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def main():
    t=time.perf_counter();c=zj(O/'protocol.json');sources=c['sources']
    for p,d in c['source_SHA256'].items():assert h(p)==d,p
    for p,d in c['scripts_SHA256'].items():assert h(O/p)==d,p
    assert c['updates']==200 and c['seed']==0
    out=O/'run';out.mkdir(exist_ok=False)
    wj(out/'started.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),protocol_SHA256=h(O/'protocol.json')))
    d=load(sources['prepared']);fit=d['fit_indices'];internal=d['internal_indices']
    assert len(fit)==488 and len(internal)==122 and set(fit).isdisjoint(internal)
    assert len(set(d['record_ids']))==610
    prior=zj(sources['prior_protocol']);assert h(sources['prepared'])==prior['source_SHA256'][sources['prepared']]
    with Path(sources['prior_action_audit']).open(encoding='utf-8-sig') as f:prevhash={r['path']:r['SHA256_before'] for r in csv.DictReader(f)}
    for s in ['fit488','internal122']:assert h(sources[s])==prevhash[sources[s]]
    ar={s:load(sources[s]) for s in ['fit488','internal122']}
    for s,ix in [('fit488',fit),('internal122',internal)]:
        z=ar[s];assert np.array_equal(z['record_ids'],d['record_ids'][ix]) and np.array_equal(z['labels'],d['labels'][ix])
        assert np.array_equal(z['PROTECTED_ANCHOR_logits'],d['anchor_logits'][ix])
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model=FixedActionSelector();params=list(model.parameters());assert sum(p.numel() for p in params)==9
    x=torch.tensor(d['SCORES_PLUS_CLS'].copy(),dtype=torch.float32);x0=arrh(x.numpy());assert not x.requires_grad and torch.isfinite(x).all()
    anchors=torch.tensor(d['anchor_logits'].copy());proposals=torch.empty_like(anchors)
    proposals[fit]=torch.tensor(ar['fit488']['SCORES_PLUS_CLS_RAW_logits']);proposals[internal]=torch.tensor(ar['internal122']['SCORES_PLUS_CLS_RAW_logits'])
    f0=arrh(anchors.numpy());f1=arrh(proposals.numpy())
    yf=torch.tensor(d['labels'][fit].copy());b0=anchors[fit].argmax(1)==yf;b1=proposals[fit].argmax(1)==yf
    gain=b1.to(torch.int64)-b0.to(torch.int64);mask=gain!=0
    assert mask.sum().item()==26 and (gain==1).sum().item()==12 and (gain==-1).sum().item()==14
    xf=x[fit][mask];targets=gain[mask].to(torch.float32)
    assert len(xf)==26 and not xf.requires_grad
    with torch.inference_mode():
        init_scores=model(x);initial,initial_actions=model.choose(init_scores,anchors,proposals)
    assert torch.equal(initial,anchors) and not initial_actions.any() and torch.count_nonzero(init_scores)==0
    model.zero_grad(set_to_none=True)
    first=F.softplus(-targets*model(xf)).mean();first.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    firstnorm=float(torch.sqrt(sum((p.grad.double()**2).sum() for p in params)))
    assert firstnorm>0
    wj(out/'initialization_receipt.json',dict(all610_logits_bitwise_equal_anchor=True,all610_actions_keep=True,finite_nonzero_gradient_norm=firstnorm,
        initial_loss=float(first.detach()),expected_initial_loss=float(np.log(2)),trainable_parameters=9,only_new_selector_parameters=True,
        original_EI_loaded=False,real_candidate_head_executed=False,internal_labels_used_in_loss=False))
    model.zero_grad(set_to_none=True)
    opt=torch.optim.Adam(params,lr=c['optimizer']['lr'],weight_decay=0.0)
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in params}
    trace=[]
    for step in range(1,201):
        opt.zero_grad(set_to_none=True);loss=F.softplus(-targets*model(xf)).mean();assert torch.isfinite(loss),'NONFINITE_LOSS'
        loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),'MISSING_OR_NONFINITE_GRADIENT'
        gn=float(torch.sqrt(sum((p.grad.double()**2).sum() for p in params)));assert gn>0,'EXACT_ZERO_GRADIENT'
        opt.step();assert all(torch.isfinite(p).all() for p in params),'NONFINITE_PARAMETER'
        trace.append(dict(update=step,loss_before_update=float(loss.detach()),gradient_norm=gn,
            parameter_norm=float(torch.sqrt(sum((p.detach().double()**2).sum() for p in params))),training_preferences=26))
    opt.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in params)
    with torch.inference_mode():score=model(x);chosen,actions=model.choose(score,anchors,proposals);prob=torch.sigmoid(score)
    final_loss=float(F.softplus(-targets*score[fit][mask]).mean())
    wc(out/'training_loss.csv',trace)
    cp=out/'selector_terminal0200.pt';torch.save(dict(state_dict=model.state_dict(),protocol_SHA256=h(O/'protocol.json'),updates=200),cp)
    wc(out/'selector_parameter_values.csv',[dict(name=n,index=i,value=float(v)) for n,p in model.named_parameters() for i,v in enumerate(p.detach().reshape(-1).tolist())])
    spec=importlib.util.spec_from_file_location('locked_acceptance',sources['checker']);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    contract=zj(sources['contract']);allmetrics={};summaries={};gates={};mt=[];cl=[];samples=[]
    for subset,ix,refkey in [('fit488',fit,'fit_reference'),('internal122',internal,'internal_reference')]:
        ids=d['record_ids'][ix];y=d['labels'][ix];z=ar[subset];ref=load(sources[refkey])
        assert np.array_equal(ids,ref['record_ids']) and np.array_equal(y,ref['labels'])
        A=anchors[ix].numpy();P=proposals[ix].numpy();S=chosen[ix].numpy();rs=score[ix].numpy();act=actions[ix].numpy();ps=prob[ix].numpy()
        models={'BASELINE_TWO_MODULE_REFERENCE':ref['BASELINE_logits'],'PROTECTED_ANCHOR':A,'FIXED_RAW_PROPOSAL':P,
                'FIXED_SAFE_PROPOSAL':z['SCORES_PLUS_CLS_SAFE_logits'],'ACTION_SELECTOR':S}
        good=A.argmax(1)==y;allmetrics[subset]={}
        for name,logits in models.items():
            met=evaluate(logits,y)['metrics']['softmax'];pred=logits.argmax(1)
            allmetrics[subset][name]=met
            mt.append(dict(subset=subset,model=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
                correct_count=int((pred==y).sum()),corrected_vs_anchor=int((~good & (pred==y)).sum()),
                new_errors_vs_anchor=int((good & (pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum())))
            for j,cn in enumerate(c['class_order']):cl.append(dict(subset=subset,model=name,class_name=cn,n=met['class_support'][j],
                Precision=met['class_precision'][j],Recall=met['recall'][j],F1=met['class_F1'][j],AP=met['class_AP'][j],AUC=met['class_AUC'][j],
                confusion_matrix_row=json.dumps(met['confusion_matrix'][j])))
        gain=(P.argmax(1)==y).astype(int)-good.astype(int);useful=gain!=0
        preferred=(gain[useful]>0);choice_right=act[useful]==preferred
        resultpred=S.argmax(1);corr=~good&(resultpred==y);harm=good&(resultpred!=y)
        summaries[subset]=dict(n=len(ix),preferences=int(useful.sum()),correct_action_choices=int(choice_right.sum()),
            adopt_actions=int(act.sum()),keeps=int((~act).sum()),correct_count=int((resultpred==y).sum()),
            corrected_vs_anchor=int(corr.sum()),new_errors_vs_anchor=int(harm.sum()),
            helpful_adopted=int((act&(gain==1)).sum()),harmful_adopted=int((act&(gain==-1)).sum()),
            helpful_missed=int((~act&(gain==1)).sum()),harmful_avoided=int((~act&(gain==-1)).sum()),
            ties_adopted=int((act&(gain==0)).sum()),action_score_min=float(rs.min()),action_score_max=float(rs.max()))
        gates[subset]=checker.check(ids,S,subset)
        for j,rid in enumerate(ids):
            row=dict(subset=subset,record_id=str(rid),true_label=int(y[j]),true_class=c['class_order'][y[j]],
                action_logit=float(rs[j]),action_probability=float(ps[j]),action=int(act[j]),
                action0_prediction=int(A[j].argmax()),action1_prediction=int(P[j].argmax()),selector_prediction=int(resultpred[j]),
                action_gain=int(gain[j]),unique_preference=bool(useful[j]),corrected=bool(corr[j]),new_error=bool(harm[j]))
            for k,cn in enumerate(c['class_order']):row[f'selected_logit_{cn}']=float(S[j,k])
            samples.append(row)
        with (out/f'{subset}_predictions.npz').open('xb') as f:
            np.savez_compressed(f,record_ids=ids,labels=y,logits=S,decision_logit=rs,adopt=act,action_probability=ps)
    assert arrh(x.numpy())==x0 and arrh(anchors.numpy())==f0 and arrh(proposals.numpy())==f1
    assert all(h(p)==v for p,v in c['source_SHA256'].items())
    eligible=all(gates[s]['preservation_passed'] for s in gates) and summaries['internal122']['correct_count']>=112
    wc(out/'comparison_metrics.csv',mt);wc(out/'per_class_metrics.csv',cl);wc(out/'per_sample_actions.csv',samples)
    wj(out/'metrics_full.json',allmetrics);wj(out/'action_summary.json',summaries);wj(out/'protection_gates.json',gates)
    wj(out/'frozen_inputs_check.json',dict(all_source_files_unchanged=True,feature_tensor_unchanged=True,anchor_logits_unchanged=True,
        fixed_proposal_logits_unchanged=True,original_models_never_loaded=True,only_selector9_parameters_optimized=True))
    wj(out/'completed.json',dict(state='COMPLETE_ONE_FIXED_ACTION_SELECTOR_SCREEN',updates=200,new_fits=1,seed=0,
        decision='EXPLORATORY_CANDIDATE_REVIEW_ONLY' if eligible else 'NO_GO_REPLACING_PROTECTED_REFERENCE',
        candidate_screen_passed=eligible,independent_generalization_passed=False,loss_initial=float(first.detach()),loss_terminal=final_loss,
        checkpoint_SHA256=h(cp),protocol_SHA256=h(O/'protocol.json'),source_SHA256=c['source_SHA256'],
        parameter_values_changed=any(torch.count_nonzero(p) for p in params),elapsed_seconds=time.perf_counter()-t,
        torch_version=torch.__version__,numpy_version=np.__version__,original_model_forward=0,GPU=False,DEV79=False,Test=False,
        no_automatic_replacement=True,no_followup=True))
    print(json.dumps(dict(state='COMPLETE',summary=summaries,protection={k:v['preservation_passed'] for k,v in gates.items()},
        candidate_screen_passed=eligible,elapsed_seconds=time.perf_counter()-t),ensure_ascii=True,indent=2))
if __name__=='__main__':
    try:main()
    except Exception:
        p=O/'run/failure.json'
        if p.parent.exists() and not p.exists():wj(p,dict(state='STOPPED_NO_AUTORETRY',traceback=traceback.format_exc()))
        raise
