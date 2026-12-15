"""Two cache-only matched fits. No upstream model, parameter search or retries."""
from pathlib import Path
import csv,json,hashlib,time,traceback,datetime,importlib.util
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from scipy.optimize import linprog
from matched_readout import MatchedContextReadout
from stable_route_kernel import apply_route_residual
from affine_readout import safe_scale
from single_label_metrics import evaluate
P=Path(__file__).resolve().parent;READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def flat(gs):return np.concatenate([v.detach().double().numpy().reshape(-1) for v in gs])
def rows_unit(a):
    v=np.linalg.norm(a,axis=1);return a[v>0]/v[v>0,None]
def replay(m,v,f,o,g,k):
    with torch.inference_mode():
        raw=m(v,f,o,g);d=raw['delta']*np.float32(k);route=apply_route_residual(g,d);logits=(torch.stack((f,o),1)*route[:,:,None]).sum(1)
    return dict(logits=logits.numpy(),delta=d.numpy(),route=route.numpy())
def main():
    start=time.monotonic();torch.set_num_threads(4);c=read(P/'protocol.json')
    for p,h in c['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    for p,h in c['scripts_SHA256'].items():assert sha(P/p)==h,p
    with np.load(mark(Path(c['input'])),allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    fit=d['fit_indices'];hold=d['internal_indices'];assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
    frozen_input_hash=sha(Path(c['input']));y=torch.from_numpy(d['labels'][fit].copy());f,o,g=[torch.from_numpy(d[k][fit].copy()) for k in ['CFP_scores','corrected_OCT_scores','anchor_route']];anchor=d['anchor_logits'][fit];keep=anchor.argmax(1)==y.numpy();assert keep.sum()==451
    with mark(Path(c['action_labels'])).open(encoding='utf-8-sig') as q:acts=list(csv.DictReader(q))
    assert [r['record_id'] for r in acts]==d['record_ids'][fit].tolist();a=np.asarray([r['action_label'] for r in acts]);ci=np.where(np.isin(a,['INCREASE_CFP','INCREASE_OCT']))[0];cfp=a[ci]=='INCREASE_CFP';assert len(ci)==28 and cfp.sum()==27
    out=P/'run';out.mkdir(exist_ok=False);trace=(out/'steps.jsonl').open('x',encoding='utf-8');models={};scales={};terminals={};inits={};lp=c['training_rule']['LP'];bt=c['training_rule']['backtracking']
    log=lambda r:(trace.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'),trace.flush())
    try:
        for arm in c['arms']:
            ad=out/arm;ad.mkdir();m=MatchedContextReadout().float().eval();params=list(m.parameters());assert sum(v.numel() for v in params)==9
            v=torch.from_numpy(d[arm][fit].copy());before={n:t.clone() for n,t in m.state_dict().items()}
            with torch.inference_mode():init=m(v,f,o,g)
            assert np.array_equal(init['logits'].numpy(),anchor) and torch.equal(init['route'],g) and torch.count_nonzero(init['delta'])==0
            accepted=attempts=0;status='BUDGET_COMPLETE';calls=1;armstart=time.monotonic()
            for step in range(1,c['max_opportunities_each']+1):
                attempts=step;r=m(v,f,o,g);calls+=1;ce=F.cross_entropy(r['logits'][ci],y[ci],reduction='none');loss=ce.mean();assert torch.isfinite(loss)
                G=flat(torch.autograd.grad(loss,params,retain_graph=True));assert np.isfinite(G).all()
                if step==1:inits[arm]=dict(logits_exact=True,route_exact=True,trainable_parameters=9,initial_gradient_norm=float(np.linalg.norm(G)),gradients_finite=True)
                if np.linalg.norm(G)<=c['training_rule']['ordinary_gradient_tolerance']:status='ZERO_GRADIENT';log(dict(arm=arm,attempt=step,stop=status));break
                per=np.stack([flat(torch.autograd.grad(ce[j],params,retain_graph=True)) for j in range(len(ci))]);means=np.stack((per[cfp].mean(0),per[~cfp].mean(0)))
                if (np.linalg.norm(means,axis=1)==0).any():status='ZERO_ACTION_GROUP_GRADIENT';log(dict(arm=arm,attempt=step,stop=status));break
                n=rows_unit(per);mn=rows_unit(means);A=np.vstack((np.column_stack((n,np.zeros(len(n)))),np.column_stack((mn,np.ones(2)))))
                sol=linprog(np.r_[np.zeros(9),-1.],A_ub=A,b_ub=np.zeros(len(A)),bounds=[(-1.,1.)]*9+[(0,None)],method=lp['method'],options=dict(primal_feasibility_tolerance=lp['primal_dual_tolerance'],dual_feasibility_tolerance=lp['primal_dual_tolerance']))
                assert sol.success,sol.message;t=float(sol.x[-1]);direction=sol.x[:9]
                if t<=lp['common_descent_minimum']:status='NO_COMMON_DESCENT';log(dict(arm=arm,attempt=step,stop=status,common_t=t));break
                assert (A@sol.x).max()<1e-7;dot=float(G@direction);assert dot<0
                old=float(loss.detach());theta=np.r_[m.output.weight.detach().numpy().reshape(-1),m.output.bias.detach().numpy()].astype(np.float64);chosen=None;last=None
                for j in range(bt['max_trials']):
                    alpha=bt['start']*bt['shrink']**j;candidate=theta+alpha*direction;pp={'output.weight':torch.from_numpy(candidate[:8].astype(np.float32)[None,:]),'output.bias':torch.from_numpy(candidate[8:].astype(np.float32))}
                    with torch.inference_mode():rr=functional_call(m,pp,(v,f,o,g),strict=True);calls+=1;cl=float(F.cross_entropy(rr['logits'][ci],y[ci]))
                    assert np.isfinite(cl);last=dict(alpha=alpha,trials=j+1,loss=cl)
                    if cl<=old+bt['armijo']*alpha*dot:chosen=(candidate,last);break
                if chosen is None:status='BACKTRACK_LIMIT';log(dict(arm=arm,attempt=step,stop=status,last_trial=last));break
                candidate,detail=chosen
                with torch.no_grad():m.output.weight.copy_(torch.from_numpy(candidate[:8].astype(np.float32)[None,:]));m.output.bias.copy_(torch.from_numpy(candidate[8:].astype(np.float32)))
                accepted+=1;assert sha(Path(c['input']))==frozen_input_hash
                log(dict(arm=arm,attempt=step,accepted_update=accepted,loss_before=old,loss_after=detail['loss'],alpha=detail['alpha'],trials=detail['trials'],common_t=t,gradient_norm=float(np.linalg.norm(G))))
            raw=replay(m,v,f,o,g,1.);k,upper,closed=safe_scale(f.numpy(),o.numpy(),g.numpy(),y.numpy(),anchor,raw['delta']);safe=replay(m,v,f,o,g,k)
            assert not (keep&(safe['logits'].argmax(1)!=y.numpy())).any()
            assert all(p.grad is None and torch.isfinite(p).all() for p in m.parameters())
            changed=any(not torch.equal(t,m.state_dict()[n]) for n,t in before.items())
            assert accepted>0 or not changed
            cp=ad/'terminal_raw.pt';torch.save(dict(state_dict=m.state_dict(),accepted_updates=accepted,attempts=attempts,stop=status,calibration_kappa=k,protocol_SHA256=sha(P/'protocol.json')),cp)
            save(ad/'fit_only_calibration.json',dict(kappa=k,safe_upper=upper,upper_closed=closed,protected_anchor_fit_correct=451,fit_new_errors_against_anchor=0,internal_used=False))
            terminals[arm]=dict(accepted_updates=accepted,attempts=attempts,stop=status,forward_calls=calls,kappa=k,elapsed_seconds=time.monotonic()-armstart,checkpoint_SHA256=sha(cp),parameter_changed=changed)
            models[arm]=m;scales[arm]=k
        save(out/'initialization_and_gradient_checks.json',inits)
        # Both fits and training-only calibrations complete before internal endpoint evaluation.
        spec=importlib.util.spec_from_file_location('locked_gain_checker',c['protection_checker']);checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
        overview=[];classrows=[];samples=[];metrics={};stats={};gates={}
        for sub,ii in [('fit488',fit),('internal122',hold)]:
            ids=d['record_ids'][ii];labels=d['labels'][ii];ff,oo,gg=[torch.from_numpy(d[key][ii].copy()) for key in ['CFP_scores','corrected_OCT_scores','anchor_route']];anchor=d['anchor_logits'][ii];old=anchor.argmax(1);good=old==labels
            arrays={'PROTECTED_ANCHOR':dict(logits=anchor,route=d['anchor_route'][ii],delta=np.zeros((len(ii),1),dtype=np.float32))}
            for arm in c['arms']:
                vv=torch.from_numpy(d[arm][ii].copy());arrays[arm+'_RAW']=replay(models[arm],vv,ff,oo,gg,1.);arrays[arm+'_SAFE']=replay(models[arm],vv,ff,oo,gg,scales[arm])
            metrics[sub]={};stats[sub]={};gates[sub]={}
            for name,vals in arrays.items():
                z=vals['logits'];pred=z.argmax(1);mt=evaluate(z,labels)['metrics']['softmax'];metrics[sub][name]=mt
                st=dict(correct_count=int((pred==labels).sum()),corrections_vs_anchor=int(((~good)&(pred==labels)).sum()),new_errors_vs_anchor=int((good&(pred!=labels)).sum()),dry_to_wet=int(((labels==1)&(pred==3)).sum()),pcv_to_wet=int(((labels==2)&(pred==3)).sum()));stats[sub][name]=st
                overview.append(dict(subset=sub,model=name,**{k:mt[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st))
                if name.endswith('_SAFE'):gates[sub][name]=checker.check(ids,z,sub)
                for j,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):classrows.append(dict(subset=sub,model=name,class_name=cn,support=mt['class_support'][j],Precision=mt['class_precision'][j],Recall=mt['recall'][j],F1=mt['class_F1'][j],AP=mt['class_AP'][j],AUC=mt['class_AUC'][j]))
                for j,rid in enumerate(ids):samples.append(dict(subset=sub,model=name,record_id=str(rid),label=int(labels[j]),anchor_prediction=int(old[j]),prediction=int(pred[j]),corrected=bool(not good[j] and pred[j]==labels[j]),new_error=bool(good[j] and pred[j]!=labels[j]),delta=float(vals['delta'][j,0]),CFP_route=float(vals['route'][j,0]),OCT_route=float(vals['route'][j,1])))
            with (out/f'{sub}_predictions.npz').open('xb') as q:np.savez_compressed(q,record_ids=ids,labels=labels,**{name+'_'+key:v for name,vals in arrays.items() for key,v in vals.items()})
        def delta_compare():
            a='SCORES_PLUS_CLS_SAFE';b='SCORES_ONLY_SAFE';ma=metrics['internal122'][a];mb=metrics['internal122'][b];ss=stats['internal122'];diff={k:ma[k]-mb[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']};v=list(diff.values())+[x-y for x,y in zip(ma['recall'],mb['recall'])]
            return dict(CLS_minus_scores=diff,correct_count_delta=ss[a]['correct_count']-ss[b]['correct_count'],new_errors_delta=ss[a]['new_errors_vs_anchor']-ss[b]['new_errors_vs_anchor'],dominance='CLS_DOMINATES' if all(x>=0 for x in v) and any(x>0 for x in v) else 'SCORES_DOMINATES' if all(x<=0 for x in v) and any(x<0 for x in v) else 'EQUAL' if all(x==0 for x in v) else 'MIXED')
        relative=delta_compare();clsname='SCORES_PLUS_CLS_SAFE';eligible=all(gates[sub][clsname]['preservation_passed'] for sub in ['fit488','internal122']) and stats['internal122'][clsname]['correct_count']>=112 and relative['dominance']=='CLS_DOMINATES'
        decision='CLS_FIXED_ENCODING_DEVELOPMENT_CANDIDATE_ONLY' if eligible else 'NO_GO_REPLACING_PROTECTED_REFERENCE'
        tab(out/'comparison_metrics.csv',overview);tab(out/'per_class_metrics.csv',classrows);tab(out/'per_sample_changes.csv',samples);save(out/'metrics_full.json',metrics);save(out/'protection_gates.json',gates);save(out/'input_information_contrast.json',dict(relative=relative,decision=decision,independent_generalization=False,do_not_select_best_arm=True))
        assert all(sha(Path(p))==h for p,h in READS.items())
        save(out/'completed.json',dict(state='COMPLETE_TWO_FIXED_MATCHED_FITS',terminals=terminals,decision=decision,source_SHA256=READS,protocol_SHA256=sha(P/'protocol.json'),prepared_inputs_unchanged=True,old_reference_not_replaced=True,new_fits=2,training_updates=sum(t['accepted_updates'] for t in terminals.values()),elapsed_seconds=time.monotonic()-start,GPU=False,upstream_forward=False,DEV79=False,Test=False,no_followup=True,completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
        print(json.dumps(dict(state='COMPLETE',terminals=terminals,decision=decision,relative=relative,internal=[r for r in overview if r['subset']=='internal122']),ensure_ascii=False,indent=2))
    except Exception as e:
        if 'm' in locals() and 'ad' in locals():torch.save(dict(state_dict=m.state_dict(),accepted_updates=accepted,attempts=attempts,diagnostic_only=True),ad/'failed_state_DIAGNOSTIC_ONLY.pt')
        save(out/'failed.json',dict(error=repr(e),traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:trace.close()
if __name__=='__main__':main()
