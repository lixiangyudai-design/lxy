"""Default: metadata preflight only. --train executes the fixed protocol when requested."""
from pathlib import Path
import argparse,ast,csv,json,hashlib,time,traceback
import numpy as np
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def read_json(p):return json.loads(p.read_text(encoding='utf-8'))
def preflight():
    c=read_json(P/'training_protocol.json')
    assert c['status']=='PROTOCOL_FIXED_TRAINING_NOT_STARTED'
    for name,h in c['source_SHA256'].items():assert sha(Path(name))==h,name
    for name in ['route_residual.py','single_label_metrics.py']:
        source=next(k for k in c['source_SHA256'] if Path(k).name==name)
        assert sha(P/name)==c['source_SHA256'][source]
        ast.parse((P/name).read_text(encoding='utf-8'))
    ast.parse(Path(__file__).read_text(encoding='utf-8'))
    split=read_json(Path(c['data']['split']));fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices'])
    assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
    assert len(set(split['fit_ids']))==488 and not set(split['fit_ids'])&set(split['holdout_ids'])
    with np.load(c['data']['cache'],allow_pickle=False) as z:
        assert z['steps'][0]==0 and z['ids'][fit].tolist()==split['fit_ids']
        y=z['labels'][fit].copy();base=z['prediction'][0,fit].copy()
        shapes={k:list(z[k][0,fit].shape) for k in ['CFP','corrected','route','prediction']}
        assert all(np.isfinite(z[k][0,fit]).all() for k in shapes)
    with Path(c['data']['action_labels']).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert [r['record_id'] for r in rows]==split['fit_ids']
    labels=np.asarray([r['action_label'] for r in rows]);keep=labels=='KEEP_OR_SAFE_INTERVAL';correct=np.isin(labels,['INCREASE_CFP','INCREASE_OCT'])
    assert np.array_equal(keep,base.argmax(1)==y)
    assert (keep.sum(),correct.sum(),(labels=='INCREASE_CFP').sum(),(labels=='INCREASE_OCT').sum())==(449,28,27,1)
    assert c['model']['trainable_parameters']==9 and c['model']['frozen_hidden_parameters']==88
    assert len(c['arms'])==3 and c['arms'][1]['decision_guard']==False and c['arms'][2]['decision_guard']==True
    assert c['budget']['max_update_opportunities_per_arm']==200
    history=next(k for k in c['source_SHA256'] if 'referral_learnability_control' in k and k.endswith('protocol.json'))
    assert read_json(Path(history))['updates_per_arm']==200
    report=dict(state='PASS_PROTOCOL_AND_METADATA_ONLY',protocol_SHA256=sha(P/'training_protocol.json'),runner_SHA256=sha(Path(__file__)),fit_count=488,internal_count=122,internal_prediction_metrics_computed=False,fit_group_counts=dict(protect=449,correct=28,exclude=11,CFP_action=27,OCT_action=1),shapes=shapes,total_new_parameters=97,trainable_parameters=9,model_instantiated=False,model_forward=0,backward=0,training_updates=0,optimizer_instances=0,DEV79=False,Test=False,three_arms_configured=True,budget_per_arm=200,training_started=False)
    return c,split,fit,hold,labels,report

def train():
    # Called only by the explicit --train mode. No training is part of default preflight.
    import torch
    from torch.nn import functional as F
    from torch.func import functional_call
    from scipy.optimize import linprog
    from route_residual import RouteConditionedResidual
    from single_label_metrics import evaluate
    torch.set_num_threads(4);torch.manual_seed(0)
    c,split,fit,hold,actions,prep=preflight()
    outdir=P/'run';outdir.mkdir(exist_ok=False);write_json(outdir/'preflight.json',prep)
    start=time.monotonic();trace=(outdir/'training_steps.jsonl').open('x',encoding='utf-8')
    def log(v):trace.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n');trace.flush()
    def hidden_hash(m):return {n:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in m.hidden.state_dict().items()}
    def flat(gs):return np.concatenate([v.detach().double().numpy().reshape(-1) for v in gs])
    def normalized(a):
        q=np.linalg.norm(a,axis=1);return a[q>0]/q[q>0,None]
    def gettheta(m):return np.r_[m.output.weight.detach().numpy().reshape(-1),m.output.bias.detach().numpy()].astype(np.float64)
    def temporary(m,theta):
        p=dict(m.named_parameters());p['output.weight']=torch.from_numpy(theta[:8].astype(np.float32)[None,:]);p['output.bias']=torch.from_numpy(theta[8:].astype(np.float32));return p
    with np.load(c['data']['cache'],allow_pickle=False) as z:
        ids=z['ids'][fit].copy();y=torch.from_numpy(z['labels'][fit].copy())
        f=torch.from_numpy(z['CFP'][0,fit].copy());o=torch.from_numpy(z['corrected'][0,fit].copy());g=torch.from_numpy(z['route'][0,fit].copy());baseline=torch.from_numpy(z['prediction'][0,fit].copy())
    protect=torch.from_numpy(actions=='KEEP_OR_SAFE_INTERVAL');corr=torch.from_numpy(np.isin(actions,['INCREASE_CFP','INCREASE_OCT']));ci=np.where(corr.numpy())[0]
    cfp=np.asarray(actions[ci]=='INCREASE_CFP');octm=~cfp;models={};terminals={}
    bt=c['update']['backtracking'];lp=c['update']['LP']
    try:
        for arm in c['arms']:
            name=arm['name'];ad=outdir/name;ad.mkdir();m=RouteConditionedResidual().float().eval()
            for p in m.hidden.parameters():p.requires_grad_(False)
            assert sum(p.numel() for p in m.parameters() if p.requires_grad)==9
            frozen=hidden_hash(m);params=list(m.output.parameters())
            with torch.inference_mode():assert torch.equal(m(f,o,g)['prediction'],baseline)
            accepted=0;attempts=0;forward_calls=1;status='BUDGET_COMPLETE';armstart=time.monotonic()
            for iteration in range(1,c['budget']['max_update_opportunities_per_arm']+1):
                attempts=iteration;current=m(f,o,g);forward_calls+=1
                logits=current['prediction'];ce=F.cross_entropy(logits[corr],y[corr],reduction='none');loss=ce.mean()
                if not torch.isfinite(loss):raise FloatingPointError(name+' nonfinite loss')
                G=flat(torch.autograd.grad(loss,params,retain_graph=True))
                if not np.isfinite(G).all():raise FloatingPointError(name+' nonfinite gradient')
                if np.linalg.norm(G)<=c['update']['ordinary_gradient_tolerance']:
                    status='ZERO_GRADIENT';log(dict(arm=name,attempt=iteration,stop=status));break
                if name=='A_MEAN_CE':direction=-G/np.max(np.abs(G));common_t=None
                else:
                    per=np.stack([flat(torch.autograd.grad(ce[j],params,retain_graph=True)) for j in range(len(ci))])
                    means=np.stack([per[cfp].mean(0),per[octm].mean(0)])
                    if (np.linalg.norm(means,axis=1)==0).any():
                        status='ZERO_ACTION_GROUP_GRADIENT';log(dict(arm=name,attempt=iteration,stop=status));break
                    n=normalized(per);mn=normalized(means)
                    A=np.vstack((np.column_stack((n,np.zeros(len(n)))),np.column_stack((mn,np.ones(2)))))
                    sol=linprog(np.r_[np.zeros(9),-1.],A_ub=A,b_ub=np.zeros(len(A)),bounds=[(-1,1)]*9+[(0,None)],method=lp['method'],options=dict(primal_feasibility_tolerance=lp['primal_dual_tolerance'],dual_feasibility_tolerance=lp['primal_dual_tolerance']))
                    if not sol.success:raise RuntimeError(name+' LP failure '+sol.message)
                    common_t=float(sol.x[-1]);direction=sol.x[:9]
                    if common_t<=lp['common_descent_minimum']:
                        status='NO_COMMON_DESCENT';log(dict(arm=name,attempt=iteration,stop=status,common_t=common_t));break
                    assert (A@sol.x).max()<1e-7
                dot=float(G@direction)
                if not np.isfinite(dot) or dot>=0:raise FloatingPointError(name+' not a descent direction')
                theta=gettheta(m);old=float(loss.detach());chosen=None;last=None
                for trial in range(bt['max_trials']):
                    alpha=bt['start']*bt['shrink']**trial
                    proposal=theta+alpha*direction
                    with torch.inference_mode():
                        candidate=functional_call(m,temporary(m,proposal),(f,o,g),strict=True);forward_calls+=1
                        candloss=float(F.cross_entropy(candidate['prediction'][corr],y[corr]))
                    if not np.isfinite(candloss) or not torch.isfinite(candidate['prediction']).all():raise FloatingPointError(name+' invalid candidate')
                    pred=candidate['prediction'].argmax(1)
                    guard=bool(torch.all(pred[protect]==y[protect]))
                    armijo=candloss<=old+bt['armijo']*alpha*dot
                    last=dict(alpha=alpha,trials=trial+1,loss=candloss,guard=guard,armijo=armijo)
                    if armijo and (guard or not arm['decision_guard']):chosen=(proposal,candidate,last);break
                if chosen is None:
                    status='BACKTRACK_LIMIT';log(dict(arm=name,attempt=iteration,stop=status,last_trial=last,loss_before=old,common_t=common_t));break
                proposal,ca,details=chosen
                with torch.no_grad():
                    m.output.weight.copy_(torch.from_numpy(proposal[:8].astype(np.float32)[None,:]));m.output.bias.copy_(torch.from_numpy(proposal[8:].astype(np.float32)))
                accepted+=1;pred=ca['prediction'].argmax(1)
                assert hidden_hash(m)==frozen and all(v.grad is None for v in m.hidden.parameters())
                log(dict(arm=name,attempt=iteration,accepted_update=accepted,loss_before=old,loss_after=details['loss'],alpha=details['alpha'],backtracking_trials=details['trials'],common_t=common_t,gradient_norm=float(np.linalg.norm(G)),directional_loss_derivative=dot,fit_corrections=int(((~protect)&(pred==y)).sum()),fit_new_errors=int((protect&(pred!=y)).sum()),elapsed_seconds=time.monotonic()-armstart))
            assert hidden_hash(m)==frozen
            endpoint=ad/'terminal.pt';torch.save(dict(state_dict=m.state_dict(),accepted_updates=accepted,attempts=attempts,stop=status,config_SHA256=prep['protocol_SHA256']),endpoint)
            models[name]=m;terminals[name]=dict(accepted_updates=accepted,attempts=attempts,stop=status,forward_calls=forward_calls,elapsed_seconds=time.monotonic()-armstart,checkpoint_SHA256=sha(endpoint),hidden_unchanged=True)
        # No internal122 labels or scores are used for updates, line search or stopping.
        with np.load(c['data']['cache'],allow_pickle=False) as z:
            hids=z['ids'][hold].copy();hy=torch.from_numpy(z['labels'][hold].copy());hf=torch.from_numpy(z['CFP'][0,hold].copy());ho=torch.from_numpy(z['corrected'][0,hold].copy());hg=torch.from_numpy(z['route'][0,hold].copy());hb=torch.from_numpy(z['prediction'][0,hold].copy())
        assert hids.tolist()==split['holdout_ids']
        metrics={};stats={};summary=[];changes=[]
        for subset,xx,yy,ff,oo,gg,bb in [('fit488',ids,y,f,o,g,baseline),('internal122',hids,hy,hf,ho,hg,hb)]:
            neutral=evaluate(bb.numpy(),yy.numpy())['metrics']['softmax'];metrics[subset]={'BASELINE':neutral};stats[subset]={}
            bn=bb.argmax(1).numpy();by=yy.numpy()
            summary.append(dict(subset=subset,model='BASELINE',**{k:neutral[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct_count=int((bn==by).sum()),corrections=0,new_errors=0,dry_to_wet=int(((by==1)&(bn==3)).sum()),pcv_to_wet=int(((by==2)&(bn==3)).sum())))
            for name,m in models.items():
                with torch.inference_mode():predout=m(ff,oo,gg)['prediction'].numpy()
                met=evaluate(predout,yy.numpy())['metrics']['softmax'];metrics[subset][name]=met
                old=bb.argmax(1).numpy();new=predout.argmax(1);labels=yy.numpy();ok=old==labels
                stat=dict(correct_count=int((new==labels).sum()),corrections=int(((~ok)&(new==labels)).sum()),new_errors=int((ok&(new!=labels)).sum()),dry_to_wet=int(((labels==1)&(new==3)).sum()),pcv_to_wet=int(((labels==2)&(new==3)).sum()))
                stats[subset][name]=stat
                summary.append(dict(subset=subset,model=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**stat))
                for i in range(len(xx)):changes.append(dict(subset=subset,model=name,record_id=str(xx[i]),true_class=int(labels[i]),baseline_prediction=int(old[i]),terminal_prediction=int(new[i]),corrected=bool((not ok[i]) and new[i]==labels[i]),new_error=bool(ok[i] and new[i]!=labels[i])))
                with (outdir/name/(subset+'_predictions.npz')).open('xb') as q:np.savez_compressed(q,record_ids=xx,labels=labels,baseline_logits=bb.numpy(),terminal_logits=predout)
        cs=stats['internal122']['C_COMMON_DIRECTION_PROTECTED'];bs=stats['internal122']['B_COMMON_DIRECTION'];cm=metrics['internal122']['C_COMMON_DIRECTION_PROTECTED'];bm=metrics['internal122']['B_COMMON_DIRECTION'];baseM=metrics['internal122']['BASELINE'];fitc=stats['fit488']['C_COMMON_DIRECTION_PROTECTED']
        gate=dict(fit_path_success=fitc['corrections']>=2 and fitc['new_errors']==0,internal_candidate=cs['corrections']>=1 and cs['new_errors']==0 and all(cm[k]>=baseM[k] for k in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(cm['recall'],baseM['recall'])),protection_specific=cs['new_errors']<bs['new_errors'] and cs['corrections']-cs['new_errors']>=bs['corrections']-bs['new_errors'] and cm['mAP']>=bm['mAP'] and cm['F1']>=bm['F1'],independent_generalization_verified=False)
        gate['combined_development_candidate']=gate['fit_path_success'] and gate['internal_candidate']
        write_json(outdir/'metrics_full.json',metrics);write_json(outdir/'candidate_gate.json',gate)
        for filename,rows in [('summary_metrics.csv',summary),('per_record_changes.csv',changes)]:
            with (outdir/filename).open('x',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        assert all(sha(Path(k))==v for k,v in c['source_SHA256'].items())
        write_json(outdir/'completed.json',dict(state='COMPLETE_FIXED_THREE_ARM_CONTROL',terminals=terminals,gate=gate,config_SHA256=prep['protocol_SHA256'],elapsed_seconds=time.monotonic()-start,DEV79=False,Test=False,no_more_experiments=True))
    except Exception as e:
        if 'm' in locals() and 'ad' in locals():
            torch.save(dict(state_dict=m.state_dict(),diagnostic_failed_state_only=True,accepted_updates=accepted,attempts=attempts),ad/'failed_last_accepted_DIAGNOSTIC_ONLY.pt')
        write_json(outdir/'failed.json',dict(error=repr(e),traceback=traceback.format_exc(),phase='CONTROLLED_FIT',auto_retry=False));raise
    finally:trace.close()

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--train',action='store_true');a=args.parse_args()
    if a.train:train()
    else:
        c,split,fit,hold,labels,receipt=preflight();write_json(P/'preflight_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
