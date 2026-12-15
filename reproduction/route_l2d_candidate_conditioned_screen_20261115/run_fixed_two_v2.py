from pathlib import Path
import csv,hashlib,importlib.util,json,random,sys,time,traceback
from datetime import datetime,timezone
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
from selector import FixedActionSelector
from single_label_metrics import evaluate

O=Path(__file__).resolve().parent
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(p,rr):
    assert rr
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def flat_grad(model):return np.concatenate([p.grad.detach().numpy().reshape(-1).astype(float) for p in model.parameters()])
def main():
    start=time.perf_counter();c=read_json(O/'execution_protocol.json');src=c['sources']
    assert c['arms']==['R1','R2'] and c['updates_each']==200
    amendment=read_json(O/'preflight_script_correction.json');assert h(__file__)==amendment['corrected_script_SHA256'];assert h(O/'execution_protocol.json')==amendment['base_protocol_SHA256']
    for p,sh in c['source_SHA256'].items():assert h(p)==sh,p
    for p,sh in c['scripts_SHA256'].items():assert h(O/p)==sh,p
    R=O/'run';R.mkdir(exist_ok=False)
    wj(R/'started.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),protocol_SHA256=h(O/'execution_protocol.json'),exact_new_fits=2,updates_per_fit=200))
    views=load(src['prepared_views']);train=load(src['prepared_training']);fit=views['fit_indices'];hold=views['internal_indices']
    assert len(fit)==488 and len(hold)==122 and set(fit).isdisjoint(hold)
    assert len(set(views['record_ids']))==610
    x=torch.tensor(views['R1_R2_candidate_conditioned'].copy());anchor=torch.tensor(views['anchor_logits'].copy());candidate=torch.tensor(views['fixed_candidate_logits'].copy())
    assert x.dtype==torch.float32 and x.shape==(610,8) and not x.requires_grad
    assert torch.isfinite(x).all() and torch.isfinite(anchor).all() and torch.isfinite(candidate).all()
    frozen={'X':ah(x.numpy()),'anchor':ah(anchor.numpy()),'candidate':ah(candidate.numpy())}
    models={};terminals={};prechecks=[];trace=[]
    for arm,n,expected_ids in [('R1',26,26),('R2',109,82)]:
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        inputs=train[arm+'_inputs'];gains=train[arm+'_gains'];weights=train[arm+'_weights'];ids=train[arm+'_record_ids']
        assert inputs.shape==(n,8) and len(set(ids))==expected_ids
        assert set(ids).issubset(set(views['record_ids'][fit])) and set(ids).isdisjoint(set(views['record_ids'][hold]))
        assert set(gains.tolist())=={-1,1} and (weights>0).all() and abs(weights.sum()-1)<1e-14
        assert abs(weights[gains==1].sum()-12/26)<1e-14 and abs(weights[gains==-1].sum()-14/26)<1e-14
        model=FixedActionSelector();params=list(model.parameters());assert sum(p.numel() for p in params)==9
        assert all(p.requires_grad for p in params) and all(p.grad is None for p in params)
        initial={k:v.detach().clone() for k,v in model.state_dict().items()}
        xx=torch.tensor(inputs.copy(),dtype=torch.float32);yy=torch.tensor(gains.copy(),dtype=torch.float32);ww=torch.tensor(weights.copy(),dtype=torch.float32)
        training_hash=(ah(xx.numpy()),ah(yy.numpy()),ah(ww.numpy()))
        with torch.inference_mode():
            ss=model(x);init,ad=model.choose(ss,anchor,candidate)
        assert torch.count_nonzero(ss)==0 and not ad.any() and torch.equal(init,anchor)
        model.zero_grad(set_to_none=True)
        initial_loss=(ww*F.softplus(-yy*model(xx))).sum();assert torch.isfinite(initial_loss)
        initial_loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        measured=flat_grad(model)
        expected=np.r_[-.5*(inputs.astype(float).T@(ww.numpy().astype(float)*gains)),-.5*np.sum(ww.numpy().astype(float)*gains)]
        assert np.linalg.norm(measured)>0
        assert np.allclose(measured,expected,rtol=1e-5,atol=1e-7),'AUTOGRAD_MISMATCH'
        assert all(torch.equal(initial[k],v) for k,v in model.state_dict().items())
        prechecks.append(dict(arm=arm,all610_initial_logits_bitwise_anchor=True,all610_initial_actions_keep=True,parameters=9,
            initial_loss=float(initial_loss.detach()),autograd_gradient=measured.tolist(),analytic_gradient=expected.tolist(),
            max_gradient_error=float(np.max(np.abs(measured-expected))),gradient_norm=float(np.linalg.norm(measured)),
            source_input_gradients_None=xx.grad is None and x.grad is None,initial_params_unchanged=True,
            positive_mass_FP32=float(ww[yy==1].sum()),negative_mass_FP32=float(ww[yy==-1].sum()),precheck_updates=0))
        model.zero_grad(set_to_none=True)
        opt=torch.optim.Adam(params,lr=c['optimizer']['lr'],weight_decay=c['optimizer']['weight_decay'])
        assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in params}
        tm=time.perf_counter()
        for step in range(1,201):
            opt.zero_grad(set_to_none=True)
            loss=(ww*F.softplus(-yy*model(xx))).sum();assert torch.isfinite(loss),'NONFINITE_LOSS'
            loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),'MISSING_OR_NONFINITE_GRADIENT'
            gn=float(np.linalg.norm(flat_grad(model)));assert gn>0,'EXACT_ZERO_GRADIENT'
            opt.step();assert all(torch.isfinite(p).all() for p in params),'NONFINITE_PARAMETER'
            trace.append(dict(arm=arm,update=step,weighted_loss_before=float(loss.detach()),gradient_norm=gn,
                parameter_norm=float(np.sqrt(sum((p.detach().numpy().astype(float)**2).sum() for p in params))),preference_rows=n,record_ids=expected_ids))
        opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params)
        with torch.inference_mode():terminal_loss=float((ww*F.softplus(-yy*model(xx))).sum())
        assert training_hash==(ah(xx.numpy()),ah(yy.numpy()),ah(ww.numpy()))
        cp=R/f'{arm}_terminal0200.pt';torch.save(dict(state_dict=model.state_dict(),updates=200,protocol_SHA256=h(O/'execution_protocol.json'),execution_script_SHA256=h(__file__),execution_correction_SHA256=h(O/'preflight_script_correction.json')),cp)
        wc(R/f'{arm}_parameters.csv',[dict(name=k,index=i,value=float(v)) for k,p in model.named_parameters() for i,v in enumerate(p.detach().reshape(-1).tolist())])
        terminals[arm]=dict(updates=200,preference_rows=n,record_ids=expected_ids,loss_initial=float(initial_loss.detach()),loss_terminal=terminal_loss,
            checkpoint_SHA256=h(cp),training_seconds=time.perf_counter()-tm,changed=any(not torch.equal(initial[k],v) for k,v in model.state_dict().items()))
        models[arm]=model.eval()
    # Only after BOTH fixed terminals exist, use internal labels for evaluation.
    wc(R/'training_loss.csv',trace);wj(R/'initialization_and_gradient_receipt.json',prechecks)
    spec=importlib.util.spec_from_file_location('locked_protection',src['checker']);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    names=['no_amd','dry_amd','pcv','wet_amd'];overall=[];perclass=[];samples=[];metrics={};gates={};actions={}
    for subset,ix,refkey,r0key in [('fit488',fit,'fit_reference','R0_fit'),('internal122',hold,'internal_reference','R0_internal')]:
        z=load(src[subset]);ref=load(src[refkey]);r0=load(src[r0key]);ids=views['record_ids'][ix];y=z['labels']
        assert np.array_equal(ids,z['record_ids']) and np.array_equal(ids,ref['record_ids']) and np.array_equal(ids,r0['record_ids'])
        assert np.array_equal(y,ref['labels']) and np.array_equal(y,r0['labels'])
        A=anchor[ix];C=candidate[ix];good=A.numpy().argmax(1)==y;cgain=(C.numpy().argmax(1)==y).astype(int)-good.astype(int);useful=cgain!=0
        arrays={'BASELINE_TWO_MODULE_REFERENCE':ref['BASELINE_logits'],'PROTECTED_ANCHOR':A.numpy(),'FIXED_RAW_PROPOSAL':C.numpy(),
            'FIXED_SAFE_PROPOSAL':z['SCORES_PLUS_CLS_SAFE_logits'],'R0_CASE_ONLY26':r0['logits']}
        details={}
        for arm,model in models.items():
            with torch.inference_mode():ss=model(x[ix]);final,ad=model.choose(ss,A,C);prob=torch.sigmoid(ss)
            arrays[arm]=final.numpy();details[arm]=dict(score=ss.numpy(),adopt=ad.numpy(),prob=prob.numpy())
        metrics[subset]={};gates[subset]={};actions[subset]={}
        for name,logits in arrays.items():
            met=evaluate(logits,y)['metrics']['softmax'];pred=logits.argmax(1);metrics[subset][name]=met
            overall.append(dict(subset=subset,model=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
                correct_count=int((pred==y).sum()),corrected_vs_anchor=int((~good&(pred==y)).sum()),new_errors_vs_anchor=int((good&(pred!=y)).sum()),
                dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum())))
            for k,cn in enumerate(names):perclass.append(dict(subset=subset,model=name,class_name=cn,n=met['class_support'][k],
                Precision=met['class_precision'][k],Recall=met['recall'][k],F1=met['class_F1'][k],AP=met['class_AP'][k],AUC=met['class_AUC'][k],
                confusion_matrix_row=json.dumps(met['confusion_matrix'][k])))
        npz=dict(record_ids=ids,labels=y,anchor_logits=A.numpy(),candidate_logits=C.numpy(),R0_logits=r0['logits'])
        for arm,v in details.items():
            pred=arrays[arm].argmax(1);ad=v['adopt'];different=A.numpy().argmax(1)!=C.numpy().argmax(1)
            actions[subset][arm]=dict(correct_count=int((pred==y).sum()),corrected=int((~good&(pred==y)).sum()),new_errors=int((good&(pred!=y)).sum()),
                preferences=int(useful.sum()),correct_action_choices=int((ad[useful]==(cgain[useful]>0)).sum()),adopted=int(ad.sum()),
                helpful_adopted=int((ad&(cgain==1)).sum()),harmful_adopted=int((ad&(cgain==-1)).sum()),same_class_adopted=int((ad&~different).sum()))
            gates[subset][arm]=checker.check(ids,arrays[arm],subset)
            npz.update({arm+'_logits':arrays[arm],arm+'_score':v['score'],arm+'_adopt':ad,arm+'_sigmoid_score':v['prob']})
            for k,rid in enumerate(ids):
                row=dict(subset=subset,arm=arm,record_id=str(rid),true_label=int(y[k]),true_class=names[y[k]],
                    anchor_pred=int(A[k].argmax()),candidate_pred=int(C[k].argmax()),R0_pred=int(r0['logits'][k].argmax()),prediction=int(pred[k]),
                    adopted=bool(ad[k]),selection_score=float(v['score'][k]),sigmoid_score=float(v['prob'][k]),gain=int(cgain[k]),
                    corrected=bool(not good[k] and pred[k]==y[k]),new_error=bool(good[k] and pred[k]!=y[k]))
                for j,cn in enumerate(names):row['logit_'+cn]=float(arrays[arm][k,j])
                samples.append(row)
        with (R/f'{subset}_predictions.npz').open('xb') as f:np.savez_compressed(f,**npz)
    assert frozen=={'X':ah(x.numpy()),'anchor':ah(anchor.numpy()),'candidate':ah(candidate.numpy())}
    for p,sh in c['source_SHA256'].items():assert h(p)==sh,p
    verdict={}
    for arm in c['arms']:
        preserves=all(gates[s][arm]['preservation_passed'] for s in gates)
        correct=actions['internal122'][arm]['correct_count']
        verdict[arm]=dict(original_protection_passed=preserves,original_candidate_bar_passed=preserves and correct>=112,
            observed114_gain_retained=correct>=114,full_current_development_bar_passed=preserves and correct>=114,
            decision='EXPLORATORY_REVIEW_ONLY' if preserves and correct>=114 else 'NO_GO_REPLACING_PROTECTED_REFERENCE')
    wc(R/'comparison_metrics.csv',overall);wc(R/'per_class_metrics.csv',perclass);wc(R/'per_sample_actions.csv',samples)
    wj(R/'metrics_full.json',metrics);wj(R/'action_summary.json',actions);wj(R/'protection_gates.json',gates);wj(R/'arm_verdicts.json',verdict)
    wj(R/'frozen_inputs_check.json',dict(all_source_hashes_unchanged=True,feature_tensor_unchanged=True,anchor_logits_unchanged=True,candidate_logits_unchanged=True,
        original_models_never_loaded=True,new9parameter_heads_only=True,new_fits=2,updates_total=400))
    wj(R/'completed.json',dict(state='COMPLETE_TWO_FIXED_MATCHED_ARMS',terminals=terminals,verdicts=verdict,
        actual_new_fits=2,actual_updates=400,elapsed_seconds=time.perf_counter()-start,
        protocol_SHA256=h(O/'execution_protocol.json'),execution_script_SHA256=h(__file__),execution_correction_SHA256=h(O/'preflight_script_correction.json'),source_SHA256=c['source_SHA256'],
        CPU_torch_version=torch.__version__,original_model_forward=0,GPU=False,DEV79=False,Test=False,
        no_auto_replacement=True,no_extra_seed=True,no_auto_followup=True))
    print(json.dumps(dict(state='COMPLETE',actions=actions,verdicts=verdict,elapsed_seconds=time.perf_counter()-start),ensure_ascii=True,indent=2))
if __name__=='__main__':
    try:main()
    except Exception:
        p=O/'run/failure.json'
        if p.parent.exists() and not p.exists():wj(p,dict(state='STOPPED_NO_AUTO_RETRY',traceback=traceback.format_exc()))
        raise
