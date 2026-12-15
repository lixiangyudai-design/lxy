"""Two precommitted CPU reliability-head fits only; never reads79 or Test."""
from pathlib import Path
import json,csv,hashlib,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from ei_bilinear_referral import EIBilinearReferral
from concat_control import ConcatReferral
P=Path(__file__).resolve().parent;R=P.parent;ROOT=R.parent;READS={};STAGE='sources';UPDATES={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def load(p,keys):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in keys}
def save(n,x):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state(m):
    h=hashlib.sha256()
    for n,v in m.state_dict().items():h.update(n.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()
def main():
    global STAGE
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    protocol=read(P/'protocol.json');split=read(P/'split_locked.json');identity=read(R/'trust4conflict_ei_train_cache_identity_20261114/cache_identity_receipt.json')
    assert identity['state']=='PASS_TRAIN_CACHED_INTERFACE_IDENTITY_ONLY'
    for p,h in protocol['source_copies_SHA256'].items():assert sha(Path(p))==h;mark(Path(p))
    paths={'cf':R/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz','baseline':R/'ei_raw_patch_region_probe_20261108/train_baseline_reference.npz','diagnostic':R/'cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz'}
    for p in paths.values():assert sha(p)==identity['source_SHA256'][str(p.resolve())]
    cf=load(paths['cf'],['ids','labels','cfp','oct_mean'])
    base=load(paths['baseline'],['ids','labels','baseline_logits','route'])
    d=load(paths['diagnostic'],['ids','labels','steps','CFP','corrected','route','prediction'])
    assert d['steps'][0]==0 and len(cf['ids'])==len(set(cf['ids']))==610
    assert all(np.array_equal(cf[k],z[k]) for z in [base,d] for k in ['ids','labels'])
    assert np.array_equal(base['baseline_logits'],d['prediction'][0]) and np.array_equal(base['route'],d['route'][0])
    fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
    assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
    assert cf['ids'][fit].tolist()==split['fit_ids'] and cf['ids'][hold].tolist()==split['holdout_ids']
    y=torch.from_numpy(cf['labels'].copy());hF=torch.from_numpy(cf['cfp'].copy());hO=torch.from_numpy(cf['oct_mean'].copy())
    scores=torch.from_numpy(np.stack([d['CFP'][0],d['corrected'][0]],1).copy());g=torch.from_numpy(base['route'].copy())
    assert torch.equal((scores*g[:,:,None]).sum(1),torch.from_numpy(base['baseline_logits']))
    target=(scores.argmax(2)==y[:,None]).float();pmax=torch.softmax(scores,2).max(2).values.numpy()
    inputs=(hF,hO,scores[:,0],scores[:,1],g)
    def forward(m,ix):return m(*(x[ix] for x in inputs))
    histories=[];preds={'MAX_SOFTMAX':pmax};checkpoints={};initial=[]
    arms=[('BILINEAR',EIBilinearReferral,12292),('CONCAT_MLP',ConcatReferral,12404)]
    for name,ctor,nparams in arms:
        STAGE=name+'_precheck';torch.manual_seed(0);m=ctor().float().cpu().eval();assert sum(t.numel() for t in m.parameters())==nparams
        if name=='BILINEAR' and (P/'BILINEAR_endpoint0200.pt').exists():
            plan=read(P/'continuation_plan.json');ck=P/'BILINEAR_endpoint0200.pt';assert sha(ck)==plan['bilinear_checkpoint_SHA256']
            stored=torch.load(ck,map_location='cpu',weights_only=True)
            assert stored['updates']==200 and stored['protocol_SHA256']==sha(P/'protocol.json') and stored['split_SHA256']==sha(P/'split_locked.json')
            m.load_state_dict(stored['state_dict'],strict=True)
            with torch.no_grad():preds[name]=forward(m,np.arange(610))['trust'].numpy().copy()
            UPDATES[name]=200
            checkpoints[name]=dict(file=ck.name,SHA256=sha(ck),final_state_SHA256=state(m),parameters=nparams,loaded_completed_fit_no_retraining=True,step_loss_history='NOT_AVAILABLE_AFTER_ORIGINAL_PROCESS_FAILURE')
            initial.append(dict(arm=name,parameters=nparams,trust_half_exact=True,train610_logits_equal=True,initial_state_SHA256='Assertions passed before saved fit in preserved original script',initial_gradient_norm='NOT_AVAILABLE_ORIGINAL_LOG_NOT_WRITTEN',hidden_zero_expected=False))
            del m
            continue
        before=state(m)
        with torch.no_grad():out=forward(m,np.arange(610))
        assert torch.equal(out['trust'],torch.full((610,2),0.5)) and torch.equal(out['prediction'],torch.from_numpy(base['baseline_logits']))
        pr=forward(m,fit)['trust'];loss=F.mse_loss(pr,target[fit]);gs=torch.autograd.grad(loss,list(m.parameters()))
        assert all(t is not None and torch.isfinite(t).all() for t in gs) and sum(float(t.square().sum()) for t in gs)>0
        if name=='CONCAT_MLP':
            assert all(torch.count_nonzero(gg)==0 for (nn,pp),gg in zip(m.named_parameters(),gs) if '.hidden.' in nn)
        assert state(m)==before and all(t.grad is None for t in m.parameters())
        initial.append(dict(arm=name,parameters=nparams,trust_half_exact=True,train610_logits_equal=True,initial_state_SHA256=before,initial_gradient_norm=float(torch.sqrt(sum(t.square().sum() for t in gs))),hidden_zero_expected=name=='CONCAT_MLP'))
        STAGE=name+'_fit200';opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0.,betas=(.9,.999),eps=1e-8);UPDATES[name]=0;m.train();first_hidden_nonzero=None
        for step in range(1,201):
            opt.zero_grad(set_to_none=True);pr=forward(m,fit)['trust'];loss=F.mse_loss(pr,target[fit]);assert torch.isfinite(loss)
            loss.backward();groupnorm={}
            for nn,pp in m.named_parameters():assert pp.grad is not None and torch.isfinite(pp.grad).all(),nn
            for branch in ['cfp','oct']:groupnorm[branch]=float(torch.sqrt(sum(pp.grad.square().sum() for nn,pp in m.named_parameters() if nn.startswith(branch+'.'))))
            if name=='CONCAT_MLP' and first_hidden_nonzero is None and any(torch.count_nonzero(pp.grad)>0 for nn,pp in m.named_parameters() if '.hidden.' in nn):first_hidden_nonzero=step
            opt.step();UPDATES[name]=step
            assert all(torch.isfinite(t).all() for t in m.parameters())
            histories.append(dict(arm=name,step=step,fit_MSE=float(loss.detach()),CFP_gradient_norm=groupnorm['cfp'],OCT_gradient_norm=groupnorm['oct']))
            with (P/'persistent_training_steps.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(histories[-1])+'\n')
        opt.zero_grad(set_to_none=True);m.eval()
        with torch.no_grad():preds[name]=forward(m,np.arange(610))['trust'].numpy().copy()
        assert np.isfinite(preds[name]).all() and all(t.grad is None for t in m.parameters())
        assert state(m)!=before
        if name=='CONCAT_MLP':assert first_hidden_nonzero is not None
        ck=P/(name+'_endpoint0200.pt')
        with ck.open('xb') as f:torch.save(dict(state_dict=m.state_dict(),updates=200,parameters=nparams,protocol_SHA256=sha(P/'protocol.json'),split_SHA256=sha(P/'split_locked.json'),scope='reliability head only; not a fused model'),f)
        checkpoints[name]=dict(file=ck.name,SHA256=sha(ck),final_state_SHA256=state(m),parameters=nparams,first_MLP_hidden_nonzero_step=first_hidden_nonzero)
        del opt,m
    STAGE='fixed_endpoint_evaluation';t=target.numpy();labels=cf['labels'];metrics=[];selection=[];details=[];coverage=[]
    classnames=['no_amd','dry_amd','pcv','wet_amd']
    for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
        correct=t.astype(bool);single=ix[correct[ix,0]!=correct[ix,1]]
        base_pick=(pmax[single,0]<=pmax[single,1]).astype(int);base_ok=correct[single,base_pick]
        for name,pr in preds.items():
            for j,b in enumerate(['CFP','OCT_ROBUST']):
                truth=t[ix,j];values=pr[ix,j]
                metrics.append(dict(split=splitname,method=name,branch=b,N=len(ix),Brier=float(np.mean((values.astype(float)-truth)**2)),MAE=float(np.mean(abs(values.astype(float)-truth))),correctness_AUROC=float(roc_auc_score(truth,values)) if len(set(truth))==2 else None))
            pick=(pr[single,0]<=pr[single,1]).astype(int);ok=correct[single,pick]
            selection.append(dict(split=splitname,method=name,exclusive_correct_cases=len(single),selected_correct=int(ok.sum()),gained_vs_pmax=int((ok&~base_ok).sum()),lost_vs_pmax=int((~ok&base_ok).sum()),net_vs_pmax=int(ok.sum()-base_ok.sum()),ties=int((pr[single,0]==pr[single,1]).sum())))
        for c,cn in enumerate(classnames):
            jj=ix[labels[ix]==c]
            for j,b in enumerate(['CFP','OCT_ROBUST']):coverage.append(dict(split=splitname,true_class=cn,branch=b,N=len(jj),correct=int(t[jj,j].sum()),incorrect=int(len(jj)-t[jj,j].sum()),correctness_AUROC_defined=len(set(t[jj,j]))==2))
        for i in ix:
            row=dict(split=splitname,record_id=str(cf['ids'][i]),true_class=classnames[labels[i]],CFP_prediction=int(scores[i,0].argmax()),OCT_prediction=int(scores[i,1].argmax()),CFP_correct=bool(t[i,0]),OCT_correct=bool(t[i,1]),exclusive_correct=bool(t[i,0]!=t[i,1]))
            for name,pr in preds.items():
                pick=0 if pr[i,0]>pr[i,1] else 1
                row[name+'_CFP_trust']=float(pr[i,0]);row[name+'_OCT_trust']=float(pr[i,1]);row[name+'_selected_branch']=['CFP','OCT'][pick];row[name+'_selection_correct']=bool(t[i,pick])
            details.append(row)
    met={name:[x for x in metrics if x['split']=='internal_development122' and x['method']==name] for name in preds}
    sel={x['method']:x for x in selection if x['split']=='internal_development122'}
    useful=all(a['Brier']<b['Brier'] for a,b in zip(met['BILINEAR'],met['MAX_SOFTMAX'])) and sel['BILINEAR']['selected_correct']>sel['MAX_SOFTMAX']['selected_correct']
    specific=useful and all(a['Brier']<=b['Brier'] for a,b in zip(met['BILINEAR'],met['CONCAT_MLP'])) and any(a['Brier']<b['Brier'] for a,b in zip(met['BILINEAR'],met['CONCAT_MLP'])) and sel['BILINEAR']['selected_correct']>sel['CONCAT_MLP']['selected_correct']
    table('reliability_metrics.csv',metrics);table('branch_selection_tradeoffs.csv',selection);table('supervision_coverage.csv',coverage);table('per_record_branch_selection.csv',details);table('training_loss_and_gradients.csv',histories)
    with (P/'predictions_TRAIN_SOURCE_ONLY.npz').open('xb') as f:np.savez_compressed(f,ids=cf['ids'],labels=labels,fit_indices=fit,holdout_indices=hold,branch_scores=scores.numpy(),branch_probabilities=torch.softmax(scores,2).numpy(),target_correctness=t,MAX_SOFTMAX=pmax,BILINEAR=preds['BILINEAR'],CONCAT_MLP=preds['CONCAT_MLP'])
    assert all(sha(Path(p))==h for p,h in READS.items()) and not torch.cuda.is_initialized()
    save('initialization_and_gradient_checks.json',initial)
    save('completed.json',dict(state='completed',updates=UPDATES,checkpoints=checkpoints,holdout_metrics=met,holdout_selection=sel,bilinear_usefulness_pass=useful,bilinear_specific_evidence_pass=specific,source_SHA256=READS,source_inputs_unchanged=True,original_model_instantiated=False,original_model_forward=0,original_parameter_updates=0,fusion_CE_training=False,head_fit_runs=2,total_across_both_processes='BILINEAR200 and CONCAT_MLP200, no repeated fit',first_attempt_failure_preserved=True,BILINEAR_step_loss_history='NOT_AVAILABLE; not regenerated by retraining',trained_heads_DEV79_evaluations=0,Test=False,CPU_only=True,elapsed_seconds=time.monotonic()-START,next='STOP_NO_EXTRA_BUDGET_OR_FORMAL_FUSION'))
    print(json.dumps(dict(selection=sel,metrics=met,usefulness=useful,specific=specific,seconds=time.monotonic()-START),indent=2))
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(stage=STAGE,error=repr(e),traceback=traceback.format_exc(),head_updates=UPDATES,auto_retry=False,stop=True));raise
