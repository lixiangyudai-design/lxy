"""Three fixed cached-head fits then one terminal evaluation. No automatic extension."""
from pathlib import Path
import csv,json,hashlib,time,traceback,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from scipy.optimize import linprog
from route_residual import RouteConditionedResidual,apply_route_residual
from single_label_metrics import evaluate
from interval_helpers import weight_interval,logit
P=Path(__file__).resolve().parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(path,v):
    with path.open('x',encoding='utf-8') as q:json.dump(v,q,ensure_ascii=False,indent=2,allow_nan=False)
def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Head(RouteConditionedResidual):
    def __init__(self,activation,seed):
        super().__init__()
        if seed!=0:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed);self.hidden=nn.Linear(10,8);self.output=nn.Linear(8,1)
                nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        if activation=='Identity':self.act=nn.Identity()
        for x in self.hidden.parameters():x.requires_grad_(False)
def frozen(m):return {n:hashlib.sha256(x.detach().numpy().tobytes()).hexdigest() for n,x in m.hidden.state_dict().items()}
def flat(gs):return np.concatenate([x.detach().double().numpy().reshape(-1) for x in gs])
def theta(m):return np.r_[m.output.weight.detach().numpy().reshape(-1),m.output.bias.detach().numpy()].astype(np.float64)
def functional_params(m,t):
    q=dict(m.named_parameters());q['output.weight']=torch.from_numpy(t[:8].astype(np.float32)[None,:]);q['output.bias']=torch.from_numpy(t[8:].astype(np.float32));return q
def unit_rows(a):
    n=np.linalg.norm(a,axis=1);return a[n>0]/n[n>0,None]
def calibration(f,o,g,y,base,delta):
    keep=base.argmax(1)==y;intervals=[]
    for i in np.where(keep)[0]:
        L,U,lc,hc,valid=weight_interval(f[i],o[i],int(y[i]));assert valid
        a=float(delta[i,0])
        if a==0:intervals.append((1.,True));continue
        q=math.log(float(g[i,0]))-math.log(float(g[i,1]));low=(logit(L)-q)/a;hi=(logit(U)-q)/a
        if a<0:low,hi,lc,hc=hi,low,hc,lc
        if low<0:low=0.;lc=True
        if hi>1:hi=1.;hc=True
        assert low==0 and lc and hi>=0
        intervals.append((hi,hc))
    upper=min(a for a,b in intervals);closed=all(b for a,b in intervals if a==upper)
    return (1. if upper==1 and closed else .99*upper),upper,closed
def data(p,idx):
    with np.load(mark(Path(p)),allow_pickle=False) as z:
        assert z['steps'][0]==0
        return z['ids'][idx].copy(),z['labels'][idx].copy(),[torch.from_numpy(z[k][0,idx].copy()) for k in ['CFP','corrected','route','prediction']]
def calibrated(m,inputs,k):
    f,o,g=inputs
    with torch.inference_mode():
        raw=m(f,o,g);d=raw['delta']*np.float32(k);route=apply_route_residual(g,d);pred=(torch.stack((f,o),1)*route[:,:,None]).sum(1)
    return pred.numpy(),d.numpy()

def main():
    torch.set_num_threads(4);p=js(P/'protocol.json');s=p['sources'];out=P/'completion';out.mkdir(exist_ok=False)
    for name,h in p['source_SHA256'].items():assert sha(Path(name))==h;mark(Path(name))
    split=js(Path(s['split']));fit=np.asarray(split['fit_indices']);ids,labels,cache=data(s['cache'],fit);f,o,g,base=cache;y=torch.from_numpy(labels)
    assert ids.tolist()==split['fit_ids']
    with mark(Path(s['action_labels'])).open(encoding='utf-8-sig') as q:actions=list(csv.DictReader(q))
    assert [r['record_id'] for r in actions]==ids.tolist()
    act=np.asarray([a['action_label'] for a in actions]);mask=np.isin(act,['INCREASE_CFP','INCREASE_OCT']);ci=np.where(mask)[0];cfp=act[ci]=='INCREASE_CFP';octm=~cfp
    assert len(ci)==28 and cfp.sum()==27 and octm.sum()==1 and (base.argmax(1).numpy()==labels).sum()==449
    rule=p['training_rule'];bt=rule['backtracking'];lp=rule['LP'];models={};scales={};terminals={};trace=(out/'steps.jsonl').open('x',encoding='utf-8')
    log=lambda r:(trace.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'),trace.flush())
    # Reference seed0 is reused and checked, never updated.
    refpath=Path(s['reference_run'])/'run/B_COMMON_DIRECTION/terminal.pt';refck=torch.load(mark(refpath),map_location='cpu',weights_only=True)
    ref=Head('GELU',0);ref.load_state_dict(refck['state_dict']);ref.eval()
    with torch.inference_mode():dr=ref(f,o,g)['delta'].numpy()
    rk,ru,rc=calibration(f.numpy(),o.numpy(),g.numpy(),labels,base.numpy(),dr)
    oldscale=js(Path(s['reference_evidence'])/'train_only_scale_receipt.json');assert rk==oldscale['kappa']
    models['MLP_SEED0_REFERENCE']=ref;scales['MLP_SEED0_REFERENCE']=rk
    # Metadata recovery only: affine training already ended at its fixed normal stop.
    recovery=js(P/'affine_auxiliary_failure_review.json')
    recovered_path=Path(recovery['source_checkpoint']);assert sha(recovered_path)==recovery['source_checkpoint_SHA256']
    affine_ck=torch.load(mark(recovered_path),map_location='cpu',weights_only=True)
    affine=Head('Identity',0).float().eval();affine.load_state_dict(affine_ck['state_dict'])
    with torch.inference_mode():affine_raw=affine(f,o,g)
    ak,au,ac=calibration(f.numpy(),o.numpy(),g.numpy(),labels,base.numpy(),affine_raw['delta'].numpy())
    assert ak==recovery['fit_calibration_kappa']
    aa=out/'AFFINE_CONTROL_SEED0';aa.mkdir()
    ap=aa/'terminal_raw.pt';torch.save(dict(state_dict=affine.state_dict(),activation='Identity',hidden_seed=0,accepted_updates=100,attempts=101,stop='NO_COMMON_DESCENT',calibration_kappa=ak,protocol_SHA256=sha(P/'protocol.json'),recovered_without_refitting=True,source_checkpoint_SHA256=sha(recovered_path),folded_implementation_not_deployed=True),ap)
    save(aa/'fit_only_calibration.json',dict(kappa=ak,safe_upper=au,upper_closed=ac,no_internal_use=True,source='Recovered completed fit, no new training'))
    models['AFFINE_CONTROL_SEED0']=affine;scales['AFFINE_CONTROL_SEED0']=ak
    terminals['AFFINE_CONTROL_SEED0']=dict(accepted_updates=100,attempts=101,stop='NO_COMMON_DESCENT',calibration_kappa=ak,frozen_hidden=True,forward_calls='See original run steps; no affine training in this completion',elapsed_seconds='Original fit only',checkpoint_SHA256=sha(ap),affine_fold_max_error=recovery['FP32_raw_fold_max_delta_error'],fold_original_bound_passed=False,recovered_without_refitting=True)
    try:
        for arm in p['new_fits'][1:]:
            name=arm['name'];ad=out/name;ad.mkdir();m=Head(arm['activation'],arm['hidden_seed']).float().eval();initial=frozen(m)
            assert sum(v.numel() for v in m.parameters())==97 and sum(v.numel() for v in m.parameters() if v.requires_grad)==9
            if arm['activation']=='Identity':assert all(torch.equal(v,ref.hidden.state_dict()[n]) for n,v in m.hidden.state_dict().items())
            with torch.inference_mode():assert torch.equal(m(f,o,g)['prediction'],base)
            parameters=list(m.output.parameters());accepted=0;attempts=0;calls=1;status='BUDGET_COMPLETE';start=time.monotonic()
            for step in range(1,p['budget']['max_opportunities_each']+1):
                attempts=step;r=m(f,o,g);calls+=1;ce=F.cross_entropy(r['prediction'][ci],y[ci],reduction='none');loss=ce.mean()
                G=flat(torch.autograd.grad(loss,parameters,retain_graph=True));assert np.isfinite(G).all() and torch.isfinite(loss)
                if np.linalg.norm(G)<=rule['ordinary_gradient_tolerance']:status='ZERO_GRADIENT';log(dict(arm=name,attempt=step,stop=status));break
                per=np.stack([flat(torch.autograd.grad(ce[j],parameters,retain_graph=True)) for j in range(len(ci))]);means=np.stack((per[cfp].mean(0),per[octm].mean(0)))
                if (np.linalg.norm(means,axis=1)==0).any():status='ZERO_GROUP_GRADIENT';log(dict(arm=name,attempt=step,stop=status));break
                v=unit_rows(per);mn=unit_rows(means);A=np.vstack((np.column_stack((v,np.zeros(len(v)))),np.column_stack((mn,np.ones(2)))))
                sol=linprog(np.r_[np.zeros(9),-1.],A_ub=A,b_ub=np.zeros(len(A)),bounds=[(-1,1)]*9+[(0,None)],method=lp['method'],options=dict(primal_feasibility_tolerance=lp['primal_dual_tolerance'],dual_feasibility_tolerance=lp['primal_dual_tolerance']))
                assert sol.success,sol.message;t=float(sol.x[-1]);d=sol.x[:9]
                if t<=lp['common_descent_minimum']:status='NO_COMMON_DESCENT';log(dict(arm=name,attempt=step,stop=status,common_t=t));break
                assert (A@sol.x).max()<1e-7;dot=float(G@d);assert dot<0
                old=float(loss.detach());current=theta(m);chosen=None;last=None
                for j in range(bt['max_trials']):
                    alpha=bt['start']*bt['shrink']**j;proposal=current+alpha*d
                    with torch.inference_mode():cand=functional_call(m,functional_params(m,proposal),(f,o,g),strict=True);calls+=1;candloss=float(F.cross_entropy(cand['prediction'][ci],y[ci]))
                    assert np.isfinite(candloss);last=dict(alpha=alpha,trials=j+1,loss=candloss)
                    if candloss<=old+bt['armijo']*alpha*dot:chosen=(proposal,last);break
                if chosen is None:status='BACKTRACK_LIMIT';log(dict(arm=name,attempt=step,stop=status,last_trial=last));break
                proposal,details=chosen
                with torch.no_grad():m.output.weight.copy_(torch.from_numpy(proposal[:8].astype(np.float32)[None,:]));m.output.bias.copy_(torch.from_numpy(proposal[8:].astype(np.float32)))
                accepted+=1;assert frozen(m)==initial
                log(dict(arm=name,attempt=step,accepted_update=accepted,loss_before=old,loss_after=details['loss'],alpha=details['alpha'],trials=details['trials'],common_t=t))
            with torch.inference_mode():raw=m(f,o,g);delta=raw['delta'].numpy()
            k,upper,closed=calibration(f.numpy(),o.numpy(),g.numpy(),labels,base.numpy(),delta)
            cal,caldelta=calibrated(m,(f,o,g),k);keep=base.argmax(1).numpy()==labels;assert not (keep&(cal.argmax(1)!=labels)).any()
            fold_error=None
            if arm['activation']=='Identity':
                with torch.inference_mode():folded=F.linear(raw['condition_features'],m.output.weight@m.hidden.weight,m.output.weight@m.hidden.bias+m.output.bias)
                fold_error=float(np.max(np.abs(folded.numpy()-delta)));assert fold_error<=1e-5
            assert frozen(m)==initial
            cp=ad/'terminal_raw.pt';torch.save(dict(state_dict=m.state_dict(),activation=arm['activation'],hidden_seed=arm['hidden_seed'],accepted_updates=accepted,attempts=attempts,stop=status,calibration_kappa=k,protocol_SHA256=sha(P/'protocol.json')),cp)
            save(ad/'fit_only_calibration.json',dict(kappa=k,safe_upper=upper,upper_closed=closed,no_internal_use=True,fit_new_errors=0))
            terminals[name]=dict(accepted_updates=accepted,attempts=attempts,stop=status,calibration_kappa=k,frozen_hidden=True,forward_calls=calls,elapsed_seconds=time.monotonic()-start,checkpoint_SHA256=sha(cp),affine_fold_max_error=fold_error)
            models[name]=m;scales[name]=k
        # All new fitting/calibration has finished before any internal labels are evaluated.
        metrics={};stats={};overview=[];classrows=[];samples=[]
        for subset,ik,idk in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
            xids,yy,cc=data(s['cache'],np.asarray(split[ik]));ff,oo,gg,bb=cc;assert xids.tolist()==split[idk]
            with np.load(mark(Path(s['constant_control'])/(subset+'_comparison_NOT_WEIGHTS.npz')),allow_pickle=False) as z:assert np.array_equal(xids,z['record_ids']);const=z['GLOBAL_CONSTANT_SAFE_logits'].copy()
            arrays={'BASELINE':bb.numpy(),'GLOBAL_CONSTANT_REFERENCE':const}
            for name,m in models.items():arrays[name]=calibrated(m,(ff,oo,gg),scales[name])[0]
            with np.load(mark(Path(s['reference_evidence'])/(subset+'_fixed_calibration_NOT_WEIGHTS.npz')),allow_pickle=False) as z:assert np.array_equal(arrays['MLP_SEED0_REFERENCE'],z['B_TRAIN_CALIBRATED_logits'])
            metrics[subset]={};stats[subset]={};old=bb.argmax(1).numpy();keep=old==yy
            for name,predout in arrays.items():
                met=evaluate(predout,yy)['metrics']['softmax'];metrics[subset][name]=met;pred=predout.argmax(1)
                st=dict(correct_count=int((pred==yy).sum()),corrections=int(((~keep)&(pred==yy)).sum()),new_errors=int((keep&(pred!=yy)).sum()),dry_to_wet=int(((yy==1)&(pred==3)).sum()),pcv_to_wet=int(((yy==2)&(pred==3)).sum()))
                stats[subset][name]=st;overview.append(dict(subset=subset,model=name,**{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st))
                for j,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):classrows.append(dict(subset=subset,model=name,true_class=cn,support=met['class_support'][j],correct=met['confusion_matrix'][j][j],Precision=met['class_precision'][j],Recall=met['recall'][j],F1=met['class_F1'][j],AP=met['class_AP'][j],AUC=met['class_AUC'][j]))
                for j in range(len(yy)):samples.append(dict(subset=subset,model=name,record_id=str(xids[j]),true_class=int(yy[j]),baseline_prediction=int(old[j]),prediction=int(pred[j]),corrected=bool(not keep[j] and pred[j]==yy[j]),new_error=bool(keep[j] and pred[j]!=yy[j])))
            with (out/(subset+'_terminal_predictions.npz')).open('xb') as q:np.savez_compressed(q,record_ids=xids,labels=yy,**{n+'_logits':a for n,a in arrays.items()})
        names=['MLP_SEED0_REFERENCE','MLP_REPEAT_SEED1','MLP_REPEAT_SEED2'];baseM=metrics['internal122']['BASELINE'];co=metrics['internal122']['GLOBAL_CONSTANT_REFERENCE'];cs=stats['internal122']['GLOBAL_CONSTANT_REFERENCE'];gates={}
        for n in names+['AFFINE_CONTROL_SEED0']:
            mm=metrics['internal122'][n];ss=stats['internal122'][n];fs=stats['fit488'][n]
            base_ok=fs['corrections']>=2 and fs['new_errors']==0 and ss['corrections']>=1 and ss['new_errors']==0 and all(mm[k]>=baseM[k] for k in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(mm['recall'],baseM['recall']))
            above=ss['correct_count']>=cs['correct_count'] and ss['new_errors']<=cs['new_errors'] and mm['F1']>co['F1'] and mm['mAP']>=co['mAP']
            gates[n]=dict(base_candidate=base_ok,above_constant=above)
        def dominates(a,b):
            am=metrics['internal122'][a];bm=metrics['internal122'][b];aa=stats['internal122'][a];bs=stats['internal122'][b]
            vals=[aa['correct_count']-bs['correct_count'],bs['new_errors']-aa['new_errors'],am['mAP']-bm['mAP'],am['F1']-bm['F1']]
            return all(x>=0 for x in vals) and any(x>0 for x in vals)
        stable=all(gates[n]['base_candidate'] and gates[n]['above_constant'] for n in names)
        nonlinear=dominates(names[0],'AFFINE_CONTROL_SEED0');affine=dominates('AFFINE_CONTROL_SEED0',names[0])
        if stable and nonlinear:decision='KEEP_NONLINEAR_VERSION_FOR_INDEPENDENT_VALIDATION_ONLY'
        elif gates['AFFINE_CONTROL_SEED0']['base_candidate'] and gates['AFFINE_CONTROL_SEED0']['above_constant'] and affine:decision='RECOMMEND_AFFINE_SIMPLIFICATION_NOT_NONLINEAR_NECESSITY'
        else:decision='NO_GO_CONFIRMING_CURRENT_THIRD_VERSION'
        summary={key:dict(mean=float(np.mean([metrics['internal122'][n][key] for n in names])),SD=float(np.std([metrics['internal122'][n][key] for n in names],ddof=1))) for key in ['mAP','mAUC','mS2','F1','accuracy']}
        table(out/'overall_metrics.csv',overview);table(out/'per_class_metrics.csv',classrows);table(out/'per_sample_changes.csv',samples);save(out/'metrics_full.json',metrics)
        save(out/'gates_and_decision.json',dict(per_model=gates,all3_MLP_initializations_pass=stable,seed0_nonlinear_dominates_affine=nonlinear,affine_dominates_seed0=affine,decision=decision,head_initialization_mean_SD=summary,whole_model_seed_mean_SD=False,independent_generalization_verified=False))
        assert all(sha(Path(k))==h for k,h in READS.items())
        save(out/'completed.json',dict(state='COMPLETE_THREE_FIXED_CLOSEOUT_FITS',terminals=terminals,decision=decision,source_SHA256=READS,protocol_SHA256=sha(P/'protocol.json'),elapsed_seconds=time.monotonic()-START,DEV79=False,Test=False,no_next_experiment=True))
        print(json.dumps(dict(state='COMPLETE',decision=decision,terminals=terminals,gates=gates),ensure_ascii=False,indent=2))
    except Exception as e:
        if 'm' in locals() and 'ad' in locals():torch.save(dict(state_dict=m.state_dict(),diagnostic_only=True,accepted_updates=accepted,attempts=attempts),ad/'failed_state_DIAGNOSTIC_ONLY.pt')
        save(out/'failed.json',dict(error=repr(e),traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:trace.close()

if __name__=='__main__':main()
