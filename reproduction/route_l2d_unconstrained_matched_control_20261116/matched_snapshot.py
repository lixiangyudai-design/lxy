from pathlib import Path
from datetime import datetime, timezone
import sys,csv,json,hashlib,time,traceback,importlib.util
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
from decision_projection import DecisionConstraints,affine32

O=Path(__file__).resolve().parent;B=O.parent
P=B/'route_l2d_candidate_conditioned_screen_20261115'
E=B/'route_l2d_fit_protection_feasibility_20261115'
G=B/'route_l2d_fit_protection_gradient_audit_20261115'
OLD=B/'route_l2d_constrained_update_precheck_20261115'
READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p,expected=None):
    p=Path(p);s=sha(p)
    if expected is not None:assert s==expected,f'INPUT_HASH_MISMATCH:{p}'
    if p in READS:assert READS[p]==s
    READS[p]=s;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(name,x):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(name,rr):
    assert rr
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def load(p,keys=None):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in (keys or z.files)}
def pins(p):
    out={}
    for line in reg(p).read_text(encoding='utf-8').splitlines():
        s,name=line.split('  ',1);out[str(Path(name).resolve())]=s
    return out
def checked(p,table):return reg(p,table[str(Path(p).resolve())])
def unchanged():
    for p,s in READS.items():assert sha(p)==s,p
def manifest(name):
    unchanged();wc(name,[dict(path=str(p),SHA256_before=s,SHA256_after=sha(p),unchanged=True) for p,s in READS.items()])
def sources():
    pp=pins(P/'SHA256SUMS.txt');ep=pins(E/'SHA256SUMS.txt');gp=pins(G/'SHA256SUMS.txt')
    c=rj(checked(P/'execution_protocol.json',pp))
    assert rj(checked(E/'review_receipt.json',ep))['B_exact_feasible_witness_verified']
    for p,s in c['source_SHA256'].items():reg(p,s) # Hash only; no internal arrays opened.
    checked(P/'run/R2_terminal0200.pt',pp)
    checked(P/'run/R2_parameters.csv',pp)
    checked(P/'run/fit488_predictions.npz',pp)
    checked(G/'fixed_state_gradient_vectors.npz',gp)
    s=c['sources'];train=load(s['prepared_training'],['R1_inputs','R1_gains','R1_record_ids',
        'R2_inputs','R2_gains','R2_weights','R2_record_ids','R2_action_names'])
    fit=load(P/'run/fit488_predictions.npz',['record_ids','labels','anchor_logits','candidate_logits','R2_logits','R2_score'])
    theta=np.array([float(r['value']) for r in rc(P/'run/R2_parameters.csv')],dtype=np.float32)
    assert theta.shape==(9,)
    required={r['record_id'] for r in rc(s['protected_IDs']) if r['subset']=='fit488'}
    y=fit['labels'];ga=fit['anchor_logits'].argmax(1)==y;gc=fit['candidate_logits'].argmax(1)==y;gr=fit['R2_logits'].argmax(1)==y
    req=np.array([gr[i] or str(r) in required for i,r in enumerate(fit['record_ids'])])
    assert not np.any(req&~ga&~gc)
    needed=set(fit['record_ids'][req&(ga!=gc)])
    t=np.array([str(r) in needed for r in train['R1_record_ids']])
    ids=train['R1_record_ids'][t];lookup={str(r):i for i,r in enumerate(fit['record_ids'])}
    missing=np.array([not gr[lookup[str(r)]] for r in ids])
    assert len(required)==454 and gr.sum()==454 and req.sum()==459 and t.sum()==22 and missing.sum()==5
    con=DecisionConstraints(train['R1_inputs'][t],train['R1_gains'][t],theta,missing,200)
    assert np.array_equal(con.raw_start,np.array([fit['R2_score'][lookup[str(r)]] for r in ids]))
    assert train['R2_inputs'].shape==(109,8) and len(set(train['R2_record_ids']))==82
    assert set(train['R2_record_ids']).issubset(set(fit['record_ids']))
    return c,train,fit,theta,con,ids

def prepare():
    started=time.perf_counter();c,t,f,theta,con,ids=sources()
    reg(OLD/'precheck_receipt.json');reg(OLD/'review_receipt.json')
    protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User continued after explanation that unnecessary confidence floor must be removed; perform corrected precheck, conditionally ONE fixed constrained continuation if it passes',
        prior_failed_protocol=str(OLD/'constrained_update_protocol.json'),
        change='Remove inherited0.1715213 confidence floor AND false Adam per-step/cumulative displacement caps. No margin/step grid or source-weight search.',
        head=dict(input_dim=8,parameters=9,solver_auxiliary_variables=9,
            auxiliary_meaning='Upper bounds on absolute parameter values for arithmetic error inequalities, not trainable/deployed model weights'),
        train=dict(warm_start='Saved R2 terminal0200',updates=200,seed=0,optimizer='Adam',lr=0.001,
            betas=[0.9,0.999],eps=1e-8,weight_decay=0.,moments='Fresh zero moments',
            objective='Unchanged R2 weighted softplus on109 rows82 IDs; original FP64 weights cast once toFP32'),
        action='score>0 adopt candidate four-class logits; otherwise anchor; fixed zero inference threshold',
        constraints=dict(required_records=459,both_actions_correct=437,choice_constraints=22,
            initially_correct=17,restore=5,
            schedule='Keep17 correct choices at every accepted update. Five missing use fixed linear recovery bounds from the conservative arithmetic start margin to zero at200. No per-case loss monotonicity.',
            b0=con.b0.tolist(),numerical_ULP_floor=con.eta,gamma40=con.gamma,
            exact_formula='S*theta - gamma40*abs(V)*t >= b(step)+eta, t>=abs(theta); eta one FP32 ULP at original score scale, independent of disease outcomes',
            protection='Actual FP32 choices must pass independently; no tolerance for wrong choices or scheduled-bound violations'),
        projection=dict(objective='Nearest Euclidean parameter vector to Adam proposal',
            variables='9 model coordinates plus9 non-model absolute-bound auxiliaries',
            solver='SLSQP analytic Jacobian, ftol1e-12,maxiter500; one call per step, no retries',
            numerical_feasibility_tolerance=1e-9,
            score_precision='Actual FP32 F.linear checked after casting; solver tolerances never relax action decisions',
            step_size='Measure actual projected displacement; Adam lr is not a hard coordinate-step bound'),
        precheck='One feasibility LP, one first-step QP and200 arithmetic existence-path checks; no weight installation or metric evaluation',
        execution='Only precheckPASS permits one200-step continuation. Terminal checkpoint sealed before opening internal prediction arrays; no intermediate held-out evaluation.',
        acceptance='Original full fit/internal protection checker unchanged; additionally internal>=116, all saved R2-correct internal IDs retained, internalmAP/mAUC>=savedR2. Failure keeps oldR2.',
        stops=['Source hash changed','Nonfinite loss/gradient/parameters','Missing or exactly zero head gradient',
            'LP/QP failure','ActualFP32 correct-choice or scheduled recovery violation','Terminal does not restore all5'],
        no_adaptive_lr=True,no_extra_seed=True,no_threshold_search=True,no_new_source_weights=True,
        no_original_EI_forward=True,no_GPU=True,no_DEV79=True,no_Test=True,no_auto_followup=True,
        causal_limit='Extra continuation budget is a confound relative to old R2; no claim that constraints cause any improvement without matched-budget control',
        source_SHA256={str(p):s for p,s in READS.items()},
        script_SHA256={n:sha(O/n) for n in ['execute.py','decision_projection.py','single_label_metrics.py']})
    wj('protocol.json',protocol)
    lp=con.endpoint()
    pre=dict(stage='CORRECTED_DECISION_ONLY_PRECHECK',LP_success=bool(lp.success),LP_status=int(lp.status),
        score_bitwise_R2=True,parameter_updates=0,new_metrics=0,internal_arrays_opened=False,
        numeric_floor=con.eta,gamma40=con.gamma,old_confidence_floor_removed=True,old_step_cap_removed=True)
    rows=[]
    if lp.success:
        endpoint=lp.x[:9]
        end=con.check(endpoint.astype(np.float32),200)
        # Existence path is algebra only; never installed as an evaluated model.
        path=[]
        for k in range(1,201):
            point=(theta.astype(float)+(k/200)*(endpoint-theta.astype(float))).astype(np.float32)
            d=con.check(point,k)
            path.append(dict(step=k,scheduled=d['scheduled'],old_choices_preserved=d['old_preserved'],
                min_schedule_slack=d['min_schedule_slack'],remaining_missing=d['unrecovered']))
        wc('arithmetic_existence_path.csv',path)
        grad=load(G/'fixed_state_gradient_vectors.npz',['R2__R2_TOTAL'])['R2__R2_TOTAL']
        # Reference first Adam proposal with reset moments; actual native optimizer independently used in run.
        proposal=theta.astype(float)-.001*grad/(np.abs(grad)+1e-8)
        point,q=con.project(proposal,1)
        pre.update(endpoint_arithmetic_choices_pass=end['terminal_required_choices_correct'],
            witness_distance_Linf=float(np.max(np.abs(endpoint-theta.astype(float)))),
            all200_arithmetic_path_pass=all(r['scheduled'] and r['old_choices_preserved'] for r in path),
            first_QP=q,first_delta_L2=float(np.linalg.norm(point.astype(float)-theta.astype(float))),
            first_delta_Linf=float(np.max(np.abs(point.astype(float)-theta.astype(float)))),
            witness_role='Arithmetic feasibility only; not a new model or classifier result')
        passed=bool(end['terminal_required_choices_correct'] and pre['all200_arithmetic_path_pass'] and q['pass_all'])
        got=con.check(point,1)
        for i,rid in enumerate(ids):rows.append(dict(record_id=str(rid),restore=bool(con.missing[i]),
            desired_action='ADOPT' if con.gains[i]>0 else 'KEEP',R2_signed_score=float(con.margin_start[i]),
            recovery_b0=float(con.b0[i]),first_QP_signed_score=float(got['signed'][i]),
            endpoint_witness_signed_score=float(end['signed'][i])))
    else:passed=False
    pre['state']='PASS_READY_FOR_SINGLE_FIXED_RUN' if passed else 'STOP_PRECHECK_FAILED_NO_TRAINING'
    wj('precheck_receipt.json',pre)
    if rows:wc('case_constraints.csv',rows)
    manifest('precheck_source_manifest.csv')
    wj('precheck_execution_log.json',dict(elapsed_seconds=time.perf_counter()-started,
        command=f'D:/python/python.exe {__file__} prepare',updates=0,optimizers=0,model_forward=0,
        internal_arrays_opened=False,Test=False,DEV79=False,read_files=[str(p) for p in READS]))
    print(json.dumps(pre,ensure_ascii=True,indent=2))

def run():
    started=time.perf_counter();p=rj(O/'protocol.json')
    assert rj(O/'precheck_receipt.json')['state']=='PASS_READY_FOR_SINGLE_FIXED_RUN'
    for name,sh in p['script_SHA256'].items():assert sha(O/name)==sh
    for path,sh in p['source_SHA256'].items():reg(path,sh)
    R=O/'run';R.mkdir(exist_ok=False)
    wj('run/started.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),protocol_SHA256=sha(O/'protocol.json'),
        one_run=True,fixed_updates=200,old_R2_never_overwritten=True))
    c,t,fit,theta0,con,ids=sources()
    lp=con.endpoint();assert lp.success,'RESTORED_FEASIBILITY_LP_FAILED'
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    theta=torch.nn.Parameter(torch.tensor(theta0.copy(),dtype=torch.float32))
    x=torch.tensor(t['R2_inputs'].copy(),dtype=torch.float32)
    y=torch.tensor(t['R2_gains'].copy(),dtype=torch.float32)
    w=torch.tensor(t['R2_weights'].copy(),dtype=torch.float32)
    assert len(w)==109 and (w>0).all() and len(set(t['R2_record_ids']))==82
    assert abs(float(t['R2_weights'][t['R2_gains']==1].sum())-12/26)<1e-14
    opt=torch.optim.Adam([theta],lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    trace=[];first_qp=None
    for k in range(1,201):
        before=theta.detach().numpy().copy()
        opt.zero_grad(set_to_none=True)
        loss=(w*F.softplus(-y*F.linear(x,theta[:8].reshape(1,8),theta[8:]).reshape(-1))).sum()
        assert torch.isfinite(loss),'NONFINITE_LOSS'
        loss.backward();assert theta.grad is not None and torch.isfinite(theta.grad).all(),'MISSING_OR_NONFINITE_GRADIENT'
        gradient=theta.grad.detach().numpy().copy();assert np.linalg.norm(gradient)>0,'ZERO_GRADIENT'
        opt.step() # Proposal plus following projection is ONE combined accepted optimizer update.
        proposed=theta.detach().numpy().astype(float).copy()
        projected,q=con.project(proposed,k)
        assert q['pass_all'],f'PROJECTION_OR_ACTUAL_FP32_PROTECTION_FAILURE step={k}: {q}'
        assert np.isfinite(projected).all(),'NONFINITE_PROJECTED_PARAMETER'
        with torch.no_grad():theta.copy_(torch.from_numpy(projected))
        opt.zero_grad(set_to_none=True);assert theta.grad is None
        actual=theta.detach().numpy().copy();d=actual.astype(float)-before.astype(float)
        row=dict(step=k,loss_before=float(loss.detach()),gradient_norm=float(np.linalg.norm(gradient)),
            native_proposal_delta_L2=float(np.linalg.norm(proposed-before.astype(float))),
            projected_delta_L2=float(np.linalg.norm(d)),projected_delta_Linf=float(np.max(np.abs(d))),
            parameter_Linf=float(np.max(np.abs(actual))),objective_first_order_change=float(gradient.astype(float)@d),**q)
        trace.append(row)
        if k==1:first_qp=q
        if k%25==0:
            wc(f'run/trace_through_{k:04d}.csv',trace)
            print(json.dumps(dict(step=k,loss=row['loss_before'],remaining=q['unrecovered'],
                preserved=q['old_preserved'],actual_delta_Linf=row['projected_delta_Linf'])),flush=True)
    assert theta.grad is None
    terminal=theta.detach().numpy().copy();final=con.check(terminal,200)
    assert final['terminal_required_choices_correct'] and final['old_preserved']
    unchanged()
    cp=R/'terminal0200.pt'
    torch.save(dict(state_dict={'decision.weight':theta[:8].detach().clone().reshape(1,8),
                                'decision.bias':theta[8:].detach().clone()},
        optimizer_state=opt.state_dict(),updates=200,warm_start_SHA256=sha(P/'run/R2_terminal0200.pt'),
        protocol_SHA256=sha(O/'protocol.json'),projection='Decision-only arithmetic-guarded constrained Adam'),cp)
    wc('run/parameters.csv',[dict(name='decision.weight' if i<8 else 'decision.bias',index=i if i<8 else 0,value=float(v)) for i,v in enumerate(terminal)])
    wc('run/training_trace.csv',trace)
    # Seal terminal BEFORE loading ANY internal prediction arrays or labels.
    wj('run/terminal_sealed.json',dict(checkpoint_SHA256=sha(cp),updates=200,terminal_accepted_constraints=22,
        internal_arrays_opened_before_sealing=False,sealed_utc=datetime.now(timezone.utc).isoformat()))
    evaluate_terminal(c,terminal)
    manifest('run/source_manifest.csv')
    wj('run/completed.json',dict(state='COMPLETE_ONE_FIXED_RUN',updates=200,new_fits=1,
        checkpoint_SHA256=sha(cp),first_QP=first_qp,elapsed_seconds=time.perf_counter()-started,
        source_hashes_unchanged=True,CPU_torch_version=torch.__version__,
        no_original_model_forward=True,no_GPU=True,no_Test=True,no_DEV79=True,no_auto_followup=True))

def evaluate_terminal(c,theta):
    from single_label_metrics import evaluate
    src=c['sources'];spec=importlib.util.spec_from_file_location('locked_checker',src['checker'])
    checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    # Only NOW open the610-input container and internal122 arrays.
    v=load(src['prepared_views'],['record_ids','fit_indices','internal_indices','R1_R2_candidate_conditioned'])
    overall=[];perclass=[];perrecord=[];gates={};extra={}
    for subset,indexkey in [('fit488','fit_indices'),('internal122','internal_indices')]:
        z=load(P/f'run/{subset}_predictions.npz',['record_ids','labels','anchor_logits','candidate_logits','R2_logits','R2_score'])
        ix=v[indexkey];X=v['R1_R2_candidate_conditioned'][ix]
        assert np.array_equal(v['record_ids'][ix],z['record_ids'])
        score=affine32(X,theta);adopt=score>0
        logits=np.where(adopt[:,None],z['candidate_logits'],z['anchor_logits'])
        y=z['labels'];base=z['anchor_logits'].argmax(1);old=z['R2_logits'].argmax(1);new=logits.argmax(1)
        masks={'ANCHOR':base==y,'R2':old==y,'UNCONSTRAINED':new==y}
        mets={}
        for name,arr in [('ANCHOR',z['anchor_logits']),('R2',z['R2_logits']),('UNCONSTRAINED',logits)]:
            m=evaluate(arr,y)['metrics']['softmax'];mets[name]=m
            overall.append(dict(subset=subset,model=name,**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
                correct=int(masks[name].sum()),corrected_vs_anchor=int((~masks['ANCHOR']&masks[name]).sum()),
                new_errors_vs_anchor=int((masks['ANCHOR']&~masks[name]).sum()),
                dry_to_wet=int(((y==1)&(arr.argmax(1)==3)).sum()),pcv_to_wet=int(((y==2)&(arr.argmax(1)==3)).sum())))
            for k,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
                perclass.append(dict(subset=subset,model=name,class_name=cn,n=m['class_support'][k],
                    Precision=m['class_precision'][k],Recall=m['recall'][k],F1=m['class_F1'][k],AP=m['class_AP'][k],AUC=m['class_AUC'][k],
                    confusion_matrix_row=json.dumps(m['confusion_matrix'][k])))
        gates[subset]=checker.check(z['record_ids'],logits,subset)
        lost=z['record_ids'][masks['R2']&~masks['UNCONSTRAINED']].tolist()
        corr=z['record_ids'][~masks['R2']&masks['UNCONSTRAINED']].tolist()
        extra[subset]=dict(corrected_vs_R2=len(corr),lost_R2_correct=len(lost),lost_records=lost,corrected_records=corr,
            mAP_change_vs_R2=mets['UNCONSTRAINED']['mAP']-mets['R2']['mAP'],
            mAUC_change_vs_R2=mets['UNCONSTRAINED']['mAUC']-mets['R2']['mAUC'])
        with (O/f'run/{subset}_predictions.npz').open('xb') as f:np.savez_compressed(f,record_ids=z['record_ids'],labels=y,
            anchor_logits=z['anchor_logits'],R2_logits=z['R2_logits'],candidate_logits=z['candidate_logits'],
            constrained_logits=logits,constrained_score=score,constrained_adopt=adopt)
        for i,rid in enumerate(z['record_ids']):
            row=dict(subset=subset,record_id=str(rid),true_label=int(y[i]),anchor_pred=int(base[i]),R2_pred=int(old[i]),new_pred=int(new[i]),
                R2_score=float(z['R2_score'][i]),new_score=float(score[i]),new_adopt=bool(adopt[i]),
                corrected_vs_R2=bool(old[i]!=y[i] and new[i]==y[i]),lost_R2_correct=bool(old[i]==y[i] and new[i]!=y[i]))
            for k in range(4):row[f'new_logit_{k}']=float(logits[i,k])
            perrecord.append(row)
    full=all(g['preservation_passed'] for g in gates.values())
    ins=next(r for r in overall if r['subset']=='internal122' and r['model']=='UNCONSTRAINED')
    retained=ins['correct']>=116 and extra['internal122']['lost_R2_correct']==0
    ranked=extra['internal122']['mAP_change_vs_R2']>=0 and extra['internal122']['mAUC_change_vs_R2']>=0
    verdict=dict(original_full_protection_passed=full,internal_R2_correct_IDs_and116_retained=retained,
        internal_mAP_mAUC_not_below_R2=ranked,development_screen_passed=bool(full and retained and ranked),
        decision='REVIEW_ONLY_NO_AUTOMATIC_REPLACEMENT' if full and retained and ranked else 'NO_GO_REPLACING_R2',
        no_independent_generalization_claim=True,no_causal_mechanism_claim_without_matched_control=True)
    wc('run/comparison_metrics.csv',overall);wc('run/per_class_metrics.csv',perclass);wc('run/per_sample_changes.csv',perrecord)
    wj('run/protection_gates.json',gates);wj('run/R2_retention.json',extra);wj('run/verdict.json',verdict)
    print(json.dumps(dict(verdict=verdict,R2_retention=extra),ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__':
    try:
        assert len(sys.argv)==2 and sys.argv[1] in ['prepare','run']
        prepare() if sys.argv[1]=='prepare' else run()
    except Exception:
        path=O/('run/failure.json' if (O/'run').exists() else 'precheck_failure.json')
        if not path.exists():
            with path.open('x',encoding='utf-8') as f:json.dump(dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()),f,ensure_ascii=False,indent=2)
        raise
