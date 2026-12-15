"""Current staged 2^3 ablation. GPU upstream exported on server; matched CPU readouts."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import sys,json,csv,hashlib,time,math,traceback
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from scipy.optimize import linprog
from route_residual import RouteConditionedResidual,apply_route_residual
from matched_readout import MatchedContextReadout
from affine_readout import safe_scale
from interval_helpers import weight_interval
from candidate_input import raw_view,fit_reference_scaling,normalize
from selector import FixedActionSelector
from single_label_metrics import evaluate,CLASS_NAMES
O=Path(__file__).resolve().parent;B=O.parent;START=time.perf_counter();READS={};COUNTS=[];EVAL_SPLITS=[]
DATA=B/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);h=sha(p)
    if p in READS:assert READS[p]==h
    READS[p]=h;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def load(p,keys=None):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in (keys or z.files)}
def wj(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(p,rr):
    assert rr
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def npz(p,**kwargs):
    with Path(p).open('xb') as f:np.savez_compressed(f,**kwargs)
def tensor(a):return torch.from_numpy(a.copy())
def flat(gs):return np.concatenate([g.detach().double().numpy().reshape(-1) for g in gs])
def unit(a):
    n=np.linalg.norm(a,axis=1);return a[n>0]/n[n>0,None]
def fused(f,o,g):return (torch.stack((f,o),1)*g[:,:,None]).sum(1)
def target_groups(f,o,g,base,y):
    ci=[];directions=[];unreachable=0
    for i in range(len(y)):
        if int(base[i].argmax())==int(y[i]):continue
        L,U,lc,uc,valid=weight_interval(f[i],o[i],int(y[i]))
        if not valid:unreachable+=1;continue
        w=float(g[i,0])/float(g[i].astype(float).sum())
        if w<float(L) or (w==float(L) and not lc):direction='CFP'
        elif w>float(U) or (w==float(U) and not uc):direction='OCT'
        else:raise AssertionError(f'Rounding-ambiguous route target at fit index{i};do not invent target')
        ci.append(i);directions.append(direction)
    return np.array(ci,dtype=int),np.array(directions),unreachable

def fit_lp(m,call,ci,groups,y,out):
    out.mkdir(exist_ok=False);params=list(m.output.parameters())
    assert sum(p.numel() for p in params)==9
    for p in m.parameters():p.requires_grad_(False)
    for p in params:p.requires_grad_(True)
    accepted=attempts=0;stop='BUDGET_COMPLETE';trace=[]
    if len(ci)==0:stop='NO_REPAIRABLE_TRAIN_ACTIONS'
    else:
        for step in range(1,201):
            attempts=step;r=call(m);ce=F.cross_entropy(r['z'][ci],y[ci],reduction='none');loss=ce.mean()
            assert torch.isfinite(loss)
            G=flat(torch.autograd.grad(loss,params,retain_graph=True));assert np.isfinite(G).all()
            if np.linalg.norm(G)<=1e-12:stop='ZERO_GRADIENT';break
            per=np.stack([flat(torch.autograd.grad(ce[j],params,retain_graph=True)) for j in range(len(ci))])
            means=np.stack([per[groups==name].mean(0) for name in ['CFP','OCT'] if np.any(groups==name)])
            if (np.linalg.norm(means,axis=1)==0).any():stop='ZERO_ACTION_GROUP_GRADIENT';break
            n=unit(per);mn=unit(means)
            A=np.vstack((np.column_stack((n,np.zeros(len(n)))),np.column_stack((mn,np.ones(len(mn))))))
            sol=linprog(np.r_[np.zeros(9),-1.],A_ub=A,b_ub=np.zeros(len(A)),bounds=[(-1.,1.)]*9+[(0,None)],method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            assert sol.success,sol.message
            t=float(sol.x[-1]);direction=sol.x[:9]
            if t<=1e-7:stop='NO_COMMON_DESCENT';break
            assert (A@sol.x).max()<1e-7
            dot=float(G@direction);assert dot<0
            theta=np.r_[m.output.weight.detach().numpy().reshape(-1),m.output.bias.detach().numpy()].astype(float)
            old=float(loss.detach());chosen=None
            for trial in range(20):
                alpha=.5**trial;cand=theta+alpha*direction
                pp=dict(m.named_parameters());pp.update({'output.weight':tensor(cand[:8].astype(np.float32)[None,:]),'output.bias':tensor(cand[8:].astype(np.float32))})
                with torch.inference_mode():cl=float(F.cross_entropy(call(m,pp)['z'][ci],y[ci]))
                assert np.isfinite(cl)
                if cl<=old+1e-4*alpha*dot:chosen=(cand,alpha,trial+1,cl);break
            if chosen is None:stop='BACKTRACK_LIMIT';break
            cand,alpha,trials,cl=chosen
            with torch.no_grad():m.output.weight.copy_(tensor(cand[:8].astype(np.float32)[None,:]));m.output.bias.copy_(tensor(cand[8:].astype(np.float32)))
            accepted+=1
            trace.append(dict(attempt=step,accepted_update=accepted,loss_before=old,loss_after=cl,alpha=alpha,trials=trials,common_t=t))
    assert all(p.grad is None for p in m.parameters())
    torch.save(dict(state_dict=m.state_dict(),accepted_updates=accepted,attempts=attempts,stop=stop),out/'terminal.pt')
    if trace:wc(out/'trace.csv',trace)
    receipt=dict(accepted_updates=accepted,attempts=attempts,stop=stop,train_targets=len(ci),
        CFP_targets=int((groups=='CFP').sum()),OCT_targets=int((groups=='OCT').sum()))
    wj(out/'receipt.json',receipt);COUNTS.append(dict(stage=str(out.relative_to(O)),**receipt))
    return m

@torch.inference_mode()
def segmented(m,f,o,g,context=None):
    n=len(f);delta=torch.empty((n,1));route=torch.empty((n,2));z=torch.empty((n,4))
    for ii in EVAL_SPLITS:
        r=m(f[ii],o[ii],g[ii]) if context is None else m(context[ii],f[ii],o[ii],g[ii])
        delta[ii]=r['delta'];route[ii]=r['route'];z[ii]=r['prediction'] if 'prediction' in r else r['logits']
    return dict(delta=delta,route=route,logits=z,prediction=z)
@torch.inference_mode()
def select_segmented(sel,x,anchor,candidate):
    score=torch.empty(len(x))
    for ii in EVAL_SPLITS:score[ii]=sel(tensor(x[ii]))
    final,ad=sel.choose(score,anchor,candidate)
    return score,final,ad

def canonical_reference(d,fit):
    """Replay existing main model, do NOT refit or select a new M111."""
    oldprep=B/'route_score_cls_matched_preparation_20261115/prepared'
    views=load(oldprep/'fixed_input_views_TRAIN_SOURCE_ONLY.npz', ['record_ids','CFP_scores','corrected_OCT_scores','original_route','anchor_route','anchor_logits','SCORES_PLUS_CLS'])
    assert np.array_equal(d['ids'],views['record_ids'])
    for field,key in [('f','CFP_scores'),('o','corrected_OCT_scores'),('g','original_route')]:assert np.array_equal(d[field],views[key]),field
    pair=load(B/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz',['cfp','oct_mean'])
    assert np.array_equal(d['cf'],pair['cfp']) and np.array_equal(d['oc'],pair['oct_mean'])
    a=RouteConditionedResidual().eval();a.load_state_dict(torch.load(reg(B/'route_decision_protected_control_stable_run_20261114/run/B_COMMON_DIRECTION/terminal.pt'),map_location='cpu',weights_only=True)['state_dict'])
    for p in a.parameters():p.requires_grad_(False)
    f,o,g=map(tensor,(d['f'],d['o'],d['g']))
    delta=segmented(a,f,o,g)['delta']
    k=rj(B/'route_guard_evidence_audit_20261114/train_only_scale_receipt.json')['kappa']
    with torch.inference_mode():ga=apply_route_residual(g,delta*np.float32(k));za=fused(f,o,ga)
    assert np.array_equal(ga.numpy(),views['anchor_route']) and np.array_equal(za.numpy(),views['anchor_logits'])
    raw=MatchedContextReadout().eval();raw.load_state_dict(torch.load(reg(B/'route_score_cls_matched_screen_20261115/run/SCORES_PLUS_CLS/terminal_raw.pt'),map_location='cpu',weights_only=True)['state_dict'])
    for p in raw.parameters():p.requires_grad_(False)
    r=segmented(raw,f,o,ga,tensor(views['SCORES_PLUS_CLS']))
    current=load(B/'route_l2d_candidate_conditioned_preparation_20261115/prepared/current_candidate_views_ZERO_UPDATE.npz')
    assert np.array_equal(r['logits'].numpy(),current['fixed_candidate_logits'])
    rv=raw_view(za.numpy(),r['logits'].numpy(),ga.numpy(),r['route'].numpy());mu,sd=fit_reference_scaling(rv,fit);x=normalize(rv,mu,sd)
    assert np.array_equal(x,current['R1_R2_candidate_conditioned'])
    sel=FixedActionSelector().eval();sel.load_state_dict(torch.load(reg(B/'route_l2d_candidate_conditioned_screen_20261115/run/R2_terminal0200.pt'),map_location='cpu',weights_only=True)['state_dict'])
    score,z,ad=select_segmented(sel,x,za,r['logits'])
    return z.numpy(),dict(full_pipeline_replayed=True,all610_anchor_candidate_context_exact=True,new_updates=0,
        reused_anchor_fit=True,reused_RAW_fit=True,reused_R2_selector=True)

def train_m3(d,fit,output):
    output.mkdir(exist_ok=False)
    ff,oo,gg=map(tensor,(d['f'],d['o'],d['g']))
    f,o,g=ff[fit],oo[fit],gg[fit];y=tensor(d['labels'][fit])
    ci,groups,unreach=target_groups(d['f'][fit],d['o'][fit],d['g'][fit],d['base'][fit],d['labels'][fit])
    anchor=RouteConditionedResidual().float().eval()
    for p in anchor.hidden.parameters():p.requires_grad_(False)
    with torch.inference_mode():assert np.array_equal(anchor(ff,oo,gg)['prediction'].numpy(),d['base'])
    def call_anchor(m,params=None):
        r=m(f,o,g) if params is None else functional_call(m,params,(f,o,g),strict=True)
        return dict(z=r['prediction'])
    anchor=fit_lp(anchor,call_anchor,ci,groups,y,output/'anchor')
    r=segmented(anchor,ff,oo,gg)
    delta=r['delta'].numpy();k,upper,closed=safe_scale(d['f'][fit],d['o'][fit],d['g'][fit],d['labels'][fit],d['base'][fit],delta[fit])
    with torch.inference_mode():ga=apply_route_residual(gg,r['delta']*np.float32(k));za=fused(ff,oo,ga)
    keep=d['base'][fit].argmax(1)==d['labels'][fit]
    assert not (keep&(za.numpy()[fit].argmax(1)!=d['labels'][fit])).any(),'Fit anchor safety failure'
    wj(output/'anchor/safe_scale.json',dict(kappa=k,upper=upper,closed=closed,fit_only=True,unreachable_fit_records=unreach))
    # Same frozen score/CLS projections and standardization recipe as current RAW generator.
    def standard(a):
        mu=a[fit].mean(0);sd=np.maximum(a[fit].std(0),1e-6);return (a-mu)/sd,mu,sd
    scores=np.concatenate((d['f']-d['f'].mean(1,keepdims=True),d['o']-d['o'].mean(1,keepdims=True),d['g']),1).astype(float)
    cls=np.concatenate((d['cf'],d['oc']),1).astype(float);rng=np.random.default_rng(0)
    rs=rng.standard_normal((10,8))/np.sqrt(10.);rh=rng.standard_normal((1536,8))/np.sqrt(1536.)
    zs,sm,ss=standard(scores@rs);zh,hm,hs=standard(cls@rh);zc,cm,cs=standard(zs+zh);context=zc.astype(np.float32)
    raw=MatchedContextReadout().float().eval()
    with torch.inference_mode():assert np.array_equal(raw(tensor(context),ff,oo,ga)['logits'].numpy(),za.numpy())
    def call_raw(m,params=None):
        args=(tensor(context[fit]),f,o,ga[fit])
        r=m(*args) if params is None else functional_call(m,params,args,strict=True)
        return dict(z=r['logits'])
    raw=fit_lp(raw,call_raw,ci,groups,y,output/'RAW')
    r=segmented(raw,ff,oo,ga,tensor(context))
    zp=r['logits'].numpy();gp=r['route'].numpy();za=za.numpy();ga=ga.numpy()
    rv=raw_view(za,zp,ga,gp);mu,sd=fit_reference_scaling(rv,fit);x=normalize(rv,mu,sd)
    gain_current=(zp[fit].argmax(1)==d['labels'][fit]).astype(int)-(za[fit].argmax(1)==d['labels'][fit]).astype(int)
    mass={1:float((gain_current==1).sum()/max(1,(gain_current!=0).sum())),
          -1:float((gain_current==-1).sum()/max(1,(gain_current!=0).sum()))}
    allX=[];allG=[];allIDs=[];allActs=[]
    acts=[('CURRENT_FIXED_CANDIDATE',zp,gp),('SUPPLEMENT_CFP_OUTPUT',d['f'],np.tile(np.array([1.,0.],np.float32),(610,1))),
          ('SUPPLEMENT_OCT_OUTPUT',d['o'],np.tile(np.array([0.,1.],np.float32),(610,1)))]
    for name,z,gc in acts:
        gains=(z[fit].argmax(1)==d['labels'][fit]).astype(int)-(za[fit].argmax(1)==d['labels'][fit]).astype(int)
        view=normalize(raw_view(za[fit],z[fit],ga[fit],gc[fit]),mu,sd);mask=gains!=0
        allX.extend(view[mask]);allG.extend(gains[mask]);allIDs.extend(d['ids'][fit][mask]);allActs.extend([name]*int(mask.sum()))
    allG=np.array(allG);allIDs=np.array(allIDs);weights=[]
    if len(allG):
        counts=Counter(allIDs);signids={sg:len(set(allIDs[allG==sg])) for sg in [-1,1]}
        weights=np.array([mass[int(gain)]/signids[int(gain)]/counts[rid] for rid,gain in zip(allIDs,allG)],float)
    sel=FixedActionSelector().float().eval();trace=[];updates=0
    if (gain_current!=0).any() and len(allG):
        xx=tensor(np.array(allX,dtype=np.float32));yy=tensor(allG.astype(np.float32));ww=tensor(np.array(weights,dtype=np.float32))
        opt=torch.optim.Adam(sel.parameters(),lr=.001,weight_decay=0.)
        for step in range(1,201):
            opt.zero_grad(set_to_none=True);loss=(ww*F.softplus(-yy*sel(xx))).sum();assert torch.isfinite(loss)
            loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in sel.parameters())
            opt.step();assert all(torch.isfinite(p).all() for p in sel.parameters());updates+=1
            trace.append(dict(step=step,loss_before=float(loss.detach())))
        opt.zero_grad(set_to_none=True)
    score,final,ad=select_segmented(sel,x,tensor(za),tensor(zp))
    (output/'selector').mkdir();torch.save(dict(state_dict=sel.state_dict(),updates=updates),output/'selector/terminal.pt')
    if trace:wc(output/'selector/trace.csv',trace)
    COUNTS.append(dict(stage=str((output/'selector').relative_to(O)),accepted_updates=updates,attempts=updates,
        stop='BUDGET_COMPLETE' if updates else 'NO_CURRENT_ACTION_PREFERENCES',train_targets=len(allG),CFP_targets=0,OCT_targets=0))
    npz(output/'frozen_transforms.npz',score_projection=rs,CLS_projection=rh,score_mean=sm,score_scale=ss,CLS_mean=hm,CLS_scale=hs,
        augmented_mean=cm,augmented_scale=cs,selector_mean=mu,selector_scale=sd)
    npz(output/'action_endpoints.npz',record_ids=d['ids'],anchor_logits=za,candidate_logits=zp,anchor_route=ga,candidate_route=gp,
        selection_score=score.numpy(),selection_adopt=ad.numpy())
    if len(allG):wc(output/'selector/training_weights.csv',[dict(record_id=str(rid),gain=int(gain),action=str(act),weight=float(w)) for rid,gain,act,w in zip(allIDs,allG,allActs,weights)])
    wj(output/'recipe_receipt.json',dict(fit_repairable=len(ci),fit_unreachable=unreach,anchor_safety_k=k,current_preferences=int((gain_current!=0).sum()),
        supplemental_total_preferences=len(allG),unique_preference_records=len(set(allIDs)),prior_masses={str(sg):v for sg,v in mass.items()},
        use_of_internal_labels=False,selector_updates=updates))
    return final.numpy()

def main():
    global EVAL_SPLITS
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);torch.use_deterministic_algorithms(True)
    reg(__file__)
    for name,pin in rj(O/'source_snapshots.json').items():
        assert sha(reg(O/name))==pin['copied_SHA256']
        assert sha(reg(pin['source']))==pin['source_SHA256']
    export=rj(DATA/'export_completed.json');assert export['state']=='COMPLETE_FROZEN_UPSTREAM_EXPORT'
    cache={}
    for name in ['MSRA_OFF','MSRA_ON']:
        p=DATA/f'{name}_train610.npz';assert sha(p)==export['outputs'][name]['SHA256'];cache[name]=load(p)
    on=cache['MSRA_ON'];off=cache['MSRA_OFF']
    for key in ['ids','labels','counts','offsets','OCT_paths']:assert np.array_equal(on[key],off[key]),key
    split=rj(B/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
    assert on['ids'][fit].tolist()==split['fit_ids'] and on['ids'][hold].tolist()==split['holdout_ids']
    EVAL_SPLITS=[fit,hold]
    domains={}
    for a in [0,1]:
        z=on if a else off
        for b in [0,1]:
            d=dict(ids=z['ids'],labels=z['labels'],cf=z['CFP_CLS'],oc=z['OCT_mean_CLS'] if b else z['OCT_first_CLS'],
                f=z['CFP_logits'] if b else z['single_CFP_logits'],o=z['corrected_OCT_logits'] if b else z['single_OCT_logits'],
                g=z['route'] if b else z['single_route'],base=z['baseline_logits'] if b else z['single_logits'])
            assert np.array_equal((np.stack((d['f'],d['o']),1)*d['g'][:,:,None]).sum(1,dtype=np.float32),d['base']),f'Native readout mismatch:{a}{b}'
            with torch.inference_mode():assert np.array_equal(RouteConditionedResidual()(tensor(d['f']),tensor(d['o']),tensor(d['g']))['prediction'].numpy(),d['base'])
            domains[a,b]=d
    # Fix all construction rules before any new readout fitting. No held-out metric evaluation yet.
    protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),source='Current server GPU export, actual original base + A_MSRA147',
        study='Frozen-upstream staged2^3 ablation;NOT eight end-to-end runs or patientOOF',
        M1='MSRA existing snapshot enabled or existing bypass;all downstream recomputed',
        M2='allOCT CLSmean plus centeredmedian together;OFF truly original sorted firstOCT',
        M3='Full original R2 three-part action pipeline;OFF drops anchor/RAW/selector together',
        M3_recipe='Anchor frozen-hidden10to8GELU route residual fit;train-only safe ray scale;RAW score+CLS projected8D correction;candidate-conditioned8D selector withcurrent+CFP+OCT preferences',
        anchor_RAW_budget='Each at most200 LP/Armijo opportunities, legitimate earlystop;same rule on observed action groups;9 trainable parameters each',
        gradient_rule='Per-record nonincrease plus mean descent over available CFP/OCT repair groups;LP1e-9,minimum1e-7,box[-1,1];Armijo20trials,.5 shrink,1e-4',
        selector='Zero initialized9params,200Adam0.001,per-record duplicate handling;positive/negative total mass inherited from THIS ARM current-fit-candidate preferences,not hardcoded counts',
        degenerate='No repairable fit cases =>zero residual;no current fit candidate preferences =>zero selector/keep anchor;record0 updates,never fabricate pairs',
        canonical='Replay and reuse saved original M111 heads with all610 inputs/outputs exact;do NOT choose a new best full model',
        new_fits='Three other upstream domains,up to3heads each;at most3*(200+200+200)=1800new accepted updates;no extra seeds/search',
        seed=0,fit_records=488,internal_records=122,shared_class_order=list(CLASS_NAMES),
        evaluation='After all readouts fixed,one fit/internal table;no79 orTest',
        safety='Freeze originals;finite values;zero-init exact;input hashes unchanged;do not apply full-model performance floors to ablated arms',
        evaluation_batch_layout='Original separate488fit/122internal;never merge into610 for learned readouts',
        CPU_torch=torch.__version__,upstream_export_environment='Server venv torch2.3.0+cu121,SDPA=1,bf16 frozen forward',
        no_Test=True,no_DEV79=True,no_hyperparameter_search=True,no_auto_followup=True,
        source_SHA256={str(p):v for p,v in READS.items()},script_SHA256=sha(__file__))
    wj(O/'protocol.json',protocol)
    # Complete M111 replay is a hard gate before any NEW fit.
    canonical,receipt=canonical_reference(domains[1,1],fit)
    oldout=np.empty_like(canonical)
    for sub,ix in [('fit488',fit),('internal122',hold)]:
        z=load(B/f'route_l2d_candidate_conditioned_screen_20261115/run/{sub}_predictions.npz',['record_ids','R2_logits'])
        assert np.array_equal(domains[1,1]['ids'][ix],z['record_ids']);oldout[ix]=z['R2_logits']
    assert np.array_equal(canonical,oldout),'Current full model not bitwise reproduced;STOP'
    wj(O/'M111_reproduction_receipt.json',receipt)
    outputs={f'M{a}{b}0':d['base'].copy() for (a,b),d in domains.items()};outputs['M111']=canonical
    (O/'readouts').mkdir(exist_ok=False)
    for a,b in [(0,0),(1,0),(0,1)]:
        arm=f'M{a}{b}1';print(json.dumps(dict(stage='FIT',arm=arm)),flush=True)
        outputs[arm]=train_m3(domains[a,b],fit,O/'readouts'/arm)
        npz(O/f'{arm}_sealed_outputs.npz',record_ids=on['ids'],logits=outputs[arm])
        print(json.dumps(dict(stage='SEALED',arm=arm)),flush=True)
    wj(O/'all_readouts_fixed.json',dict(all8_outputs_fixed=True,new_updates=sum(r['accepted_updates'] for r in COUNTS),
        internal_metrics_computed_before_this=False))
    metrics=[];classes=[];records=[]
    for subset,ix in [('fit488',fit),('internal122',hold)]:
        y=on['labels'][ix];base=outputs['M000'][ix].argmax(1);full=outputs['M111'][ix].argmax(1)
        payload=dict(record_ids=on['ids'][ix],labels=y)
        for arm in sorted(outputs):
            z=outputs[arm][ix];m=evaluate(z,y)['metrics']['softmax'];pred=z.argmax(1);payload[arm+'_logits']=z
            metrics.append(dict(subset=subset,arm=arm,M1=int(arm[1]),M2=int(arm[2]),M3=int(arm[3]),correct=int((pred==y).sum()),
                **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
                corrected_vs_EI=int(((base!=y)&(pred==y)).sum()),new_errors_vs_EI=int(((base==y)&(pred!=y)).sum()),
                corrected_vs_full=int(((full!=y)&(pred==y)).sum()),lost_full_correct=int(((full==y)&(pred!=y)).sum())))
            for k,cn in enumerate(CLASS_NAMES):classes.append(dict(subset=subset,arm=arm,class_name=cn,n=m['class_support'][k],
                AP=m['class_AP'][k],AUC=m['class_AUC'][k],Precision=m['class_precision'][k],Recall=m['recall'][k],F1=m['class_F1'][k],confusion_matrix_row=json.dumps(m['confusion_matrix'][k])))
            for i,rid in enumerate(on['ids'][ix]):records.append(dict(subset=subset,arm=arm,record_id=str(rid),true_class=CLASS_NAMES[y[i]],prediction=CLASS_NAMES[pred[i]],EI_prediction=CLASS_NAMES[base[i]],full_prediction=CLASS_NAMES[full[i]]))
        npz(O/f'{subset}_all8_predictions.npz',**payload)
    wc(O/'complete_metrics.csv',metrics);wc(O/'per_class_metrics.csv',classes);wc(O/'per_record_predictions.csv',records)
    wc(O/'actual_training_budget.csv',COUNTS)
    for p,h in READS.items():assert sha(p)==h,p
    wc(O/'source_manifest.csv',[dict(path=str(p),SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READS.items()])
    wj(O/'completed.json',dict(state='COMPLETE_CURRENT8_FROZEN_STAGE_ABLATION',new_updates=sum(r['accepted_updates'] for r in COUNTS),
        elapsed_seconds=time.perf_counter()-START,all_original_inputs_unchanged=True,Test=False,DEV79=False,
        upstream_export_server=True,small_readout_fitting_local_matched_CPU=True,no_auto_followup=True))
    print(json.dumps(dict(state='COMPLETE',internal_metrics=[r for r in metrics if r['subset']=='internal122']),ensure_ascii=True,indent=2))
if __name__=='__main__':
    try:main()
    except Exception:
        p=O/'failure.json'
        if not p.exists():wj(p,dict(state='STOP_NO_AUTOMATIC_TRAINING_RETRY',traceback=traceback.format_exc(),actual_budget_so_far=COUNTS))
        raise
