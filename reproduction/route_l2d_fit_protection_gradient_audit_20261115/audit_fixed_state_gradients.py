"""Saved R1/R2 scalar readout gradients only. No optimizer or parameter update."""
from pathlib import Path
import csv,hashlib,json,time
from datetime import datetime,timezone
import numpy as np
import torch
from torch.nn import functional as F

O=Path(__file__).resolve().parent;B=O.parent;P=B/'route_l2d_candidate_conditioned_screen_20261115'
T=time.perf_counter();READS={};AUTOGRAD_CALLS=0
CN=['no_amd','dry_amd','pcv','wet_amd']
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p)
    if p not in READS:READS[p]=h(p)
    return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def zj(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr,n
    keys=list(rr[0]);assert all(set(r)==set(keys) for r in rr),n
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
pin={}
for line in reg(P/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    sh,path=line.split('  ',1);pin[str(Path(path).resolve())]=sh
def checked(p):
    p=reg(p);assert h(p)==pin[str(p.resolve())],p;return p
c=rj(checked(P/'execution_protocol.json'));done=rj(checked(P/'run/completed.json'));rj(checked(P/'review_receipt.json'))
gates=rj(checked(P/'run/protection_gates.json'));src=c['sources']
wj('protocol.json',dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    scope='Fixed-state readout gradient attribution of R2 fit protection failures',
    states=['saved R1 step200','saved R2 step200'],
    targets='all5 missing fit-protected records, separately3 new anchor errors and2 existing anchor gaps',
    losses='actual prepared R2 weighted current26/auxCFP72/auxOCT11 terms; R1 original26 loss as a separate reference',
    projection='-dot([x_case,1], loss gradient): unit ordinary-gradient-descent change of adoption score; no step taken',
    own_action_analysis='current case own term, other current terms, same-record auxiliary terms, other-record auxiliary terms',
    precision='real CPU FP32 F.linear+softplus+autograd, same scalar-readout path as training; FP64 analytical check',
    limitations=['Two fixed states, not a history reconstruction','Unit GD is not actual Adam trajectory','Internal122 not used for gradients or choosing weights'],
    no_optimizer=True,no_parameter_update=True,no_NEW_predictions=True,no_original_model_forward=True,no_GPU=True,no_DEV79=True,no_Test=True,no_auto_followup=True))

train=zj(checked(src['prepared_training']));views=zj(checked(src['prepared_views']));fit=zj(checked(P/'run/fit488_predictions.npz'))
protected=rc(checked(src['protected_IDs']))
idx=views['fit_indices'];assert len(idx)==488 and np.array_equal(fit['record_ids'],views['record_ids'][idx])
assert set(train['R2_record_ids']).issubset(set(fit['record_ids']))
X=train['R2_inputs'].astype(np.float32);y=train['R2_gains'].astype(np.float32);w=train['R2_weights'].astype(np.float32)
names=train['R2_action_names'];ids=train['R2_record_ids'];assert X.shape==(109,8)
mc=names=='CURRENT_FIXED_CANDIDATE';mf=names=='SUPPLEMENT_CFP_OUTPUT';mo=names=='SUPPLEMENT_OCT_OUTPUT';ma=mf|mo
assert (mc|ma).all() and not (mc&ma).any() and (mc.sum(),mf.sum(),mo.sum())==(26,72,11)
assert np.array_equal(X[mc],train['R1_inputs']) and np.array_equal(y[mc],train['R1_gains'])
assert np.array_equal(ids[mc],train['R1_record_ids'])
masked_groups={'CURRENT_R2_WEIGHT':mc,'AUX_CFP':mf,'AUX_OCT':mo,'AUX_TOTAL':ma,'R2_TOTAL':np.ones(109,bool)}
case_ids=[v['records'] for v in gates['fit488']['R2']['violations'] if v['kind']=='LOST_PROTECTED_CORRECT_RECORDS'][0]
assert len(case_ids)==5 and len(set(case_ids))==5
lookup={str(r):j for j,r in enumerate(fit['record_ids'])};allprotected={r['record_id'] for r in protected if r['subset']=='fit488'}
assert set(case_ids).issubset(allprotected)
cases=[]
for rid in case_ids:
    k=lookup[rid];true=int(fit['labels'][k]);pa=int(fit['anchor_logits'][k].argmax());p0=int(fit['R0_logits'][k].argmax());p1=int(fit['R1_logits'][k].argmax());p2=int(fit['R2_logits'][k].argmax());pc=int(fit['candidate_logits'][k].argmax())
    g=int(pc==true)-int(pa==true);ci=np.flatnonzero(mc&(ids==rid));assert len(ci)==1 and y[ci[0]]==g
    current_input=views['R1_R2_candidate_conditioned'][idx[k]];assert np.array_equal(current_input,X[ci[0]])
    role='NEW_ANCHOR_ERROR_ALREADY_IN_R1' if pa==true and p1!=true else 'NEW_ANCHOR_ERROR_ONLY_IN_R2' if pa==true else 'PREEXISTING_ANCHOR_GAP_REPAIRED_R1_LOST_R2'
    assert p2!=true
    cases.append(dict(record_id=rid,true_class=CN[true],anchor_pred=CN[pa],R0_pred=CN[p0],R1_pred=CN[p1],R2_pred=CN[p2],candidate_pred=CN[pc],
        role=role,anchor_correct=pa==true,R1_correct=p1==true,R2_correct=p2==true,current_gain=g,current_pair_index=int(ci[0]),
        current_pair_weight=float(w[ci[0]]),R1_saved_score=float(fit['R1_score'][k]),R2_saved_score=float(fit['R2_score'][k])))
assert sum(r['anchor_correct'] for r in cases)==3
assert sum(r['role']=='NEW_ANCHOR_ERROR_ALREADY_IN_R1' for r in cases)==2
assert sum(r['role']=='NEW_ANCHOR_ERROR_ONLY_IN_R2' for r in cases)==1
assert sum(not r['anchor_correct'] for r in cases)==2
wc('five_protected_case_identity.csv',cases)

mass=[]
for name,mask in masked_groups.items():
    total=float(np.sum(w[mask].astype(float)));pos=float(w[mask&(y==1)].astype(float).sum());neg=float(w[mask&(y==-1)].astype(float).sum())
    mass.append(dict(group=name,rows=int(mask.sum()),mass=total,helpful_mass=pos,harmful_mass=neg,helpful_fraction_inside_group=pos/total,harmful_fraction_inside_group=neg/total))
mass.append(dict(group='R1_REFERENCE',rows=26,mass=float(train['R1_weights'].sum()),helpful_mass=12/26,harmful_mass=14/26,
    helpful_fraction_inside_group=12/26,harmful_fraction_inside_group=14/26))
wc('loss_mass_by_source.csv',mass)

params={}
for state in ['R1','R2']:
    pp=rc(checked(P/f'run/{state}_parameters.csv'))
    v=np.array([float(r['value']) for r in pp if r['name']=='decision.weight']+[float(r['value']) for r in pp if r['name']=='decision.bias'],np.float32)
    assert v.shape==(9,);params[state]=v
    cp=checked(P/f'run/{state}_terminal0200.pt');assert h(cp)==done['terminals'][state]['checkpoint_SHA256']

torch.set_num_threads(4);xx=torch.tensor(X.copy());yy=torch.tensor(y.copy());ww=torch.tensor(w.copy())
x1=torch.tensor(train['R1_inputs'].copy());y1=torch.tensor(train['R1_gains'].astype(np.float32));w1=torch.tensor(train['R1_weights'].astype(np.float32))
norms=[];cosines=[];projections=[];all_source_effects=[];vectors={};checks=[]
max_native_analytic=0.;max_sum_error=0.
def get_grad(loss,theta):
    global AUTOGRAD_CALLS
    AUTOGRAD_CALLS+=1
    g=torch.autograd.grad(loss,theta,retain_graph=True,create_graph=False)[0]
    assert torch.isfinite(g).all()
    return g.detach().numpy().astype(float)
for state in ['R1','R2']:
    theta=torch.tensor(params[state].copy(),requires_grad=True);before=hashlib.sha256(theta.detach().numpy().tobytes()).hexdigest()
    score=F.linear(xx,theta[:8].reshape(1,8),theta[8:]).squeeze(1);lossvec=ww*F.softplus(-yy*score)
    assert torch.isfinite(lossvec).all()
    grads={name:get_grad(lossvec[torch.from_numpy(mask)].sum(),theta) for name,mask in masked_groups.items()}
    r1score=F.linear(x1,theta[:8].reshape(1,8),theta[8:]).squeeze(1)
    grads['R1_REFERENCE']=get_grad((w1*F.softplus(-y1*r1score)).sum(),theta)
    # Independent analytic gradient using the same saved FP32 values in FP64 arithmetic.
    z64=X.astype(float)@params[state][:8].astype(float)+float(params[state][8]);xb=np.column_stack((X.astype(float),np.ones(109)))
    coef=-w.astype(float)*y.astype(float)*np.exp(-np.logaddexp(0.,y.astype(float)*z64))
    per=coef[:,None]*xb
    for name,mask in masked_groups.items():
        independent=per[mask].sum(0);err=float(np.abs(independent-grads[name]).max());max_native_analytic=max(max_native_analytic,err)
        assert np.allclose(independent,grads[name],rtol=1e-5,atol=1e-7),(state,name,err)
    sumerr=float(np.max(np.abs(grads['CURRENT_R2_WEIGHT']+grads['AUX_CFP']+grads['AUX_OCT']-grads['R2_TOTAL'])))
    max_sum_error=max(max_sum_error,sumerr);assert sumerr<1e-7
    for name,g in grads.items():
        vectors[state+'__'+name]=g
        norms.append(dict(state=state,group=name,gradient_norm=float(np.linalg.norm(g)),weight_gradient_norm=float(np.linalg.norm(g[:8])),bias_gradient=float(g[8]),
            weighted_group_loss=float(lossvec[torch.from_numpy(masked_groups[name])].sum().detach()) if name in masked_groups else float((w1*F.softplus(-y1*r1score)).sum().detach()),
            interpretation='Actual weighted loss group at fixed saved state; not normalized to equal source mass'))
    for a,b in [('CURRENT_R2_WEIGHT','AUX_TOTAL'),('CURRENT_R2_WEIGHT','AUX_CFP'),('CURRENT_R2_WEIGHT','AUX_OCT'),('R1_REFERENCE','AUX_TOTAL')]:
        ga,gb=grads[a],grads[b];den=np.linalg.norm(ga)*np.linalg.norm(gb)
        cosines.append(dict(state=state,group_a=a,group_b=b,cosine=None if den==0 else float(ga@gb/den),dot=float(ga@gb),both_nonzero=bool(den)))
    for case in cases:
        rid=case['record_id'];ci=case['current_pair_index'];v=xb[ci];own_aux=ma&(ids==rid)
        self_current=get_grad(lossvec[ci],theta)
        self_aux=get_grad(lossvec[torch.from_numpy(own_aux)].sum(),theta)
        pieces={'SELF_CURRENT':self_current,'OTHER_CURRENT':grads['CURRENT_R2_WEIGHT']-self_current,
            'SAME_RECORD_AUX':self_aux,'OTHER_RECORD_AUX':grads['AUX_TOTAL']-self_aux}
        native_score=float(score[ci].detach());assert (native_score>0)==(case[state+'_saved_score']>0)
        effect={name:float(-v@g) for name,g in grads.items()}
        pieceeffect={name:float(-v@g) for name,g in pieces.items()}
        residual=effect['R2_TOTAL']-sum(pieceeffect.values())
        targetdir=case['current_gain']
        observed_delta=float(case['R2_saved_score']-case['R1_saved_score'])
        delta_exact=float(v@(params['R2'].astype(float)-params['R1'].astype(float)))
        row=dict(state=state,record_id=rid,true_class=case['true_class'],role=case['role'],desired_score_direction='INCREASE_ADOPT' if targetdir==1 else 'DECREASE_KEEP',
            saved_score=case[state+'_saved_score'],recomputed_FP32_score=native_score,
            self_current_effect=pieceeffect['SELF_CURRENT'],other_current_effect=pieceeffect['OTHER_CURRENT'],
            same_record_aux_effect=pieceeffect['SAME_RECORD_AUX'],other_record_aux_effect=pieceeffect['OTHER_RECORD_AUX'],
            current_group_effect=effect['CURRENT_R2_WEIGHT'],aux_group_effect=effect['AUX_TOTAL'],
            aux_CFP_effect=effect['AUX_CFP'],aux_OCT_effect=effect['AUX_OCT'],R2_total_effect=effect['R2_TOTAL'],
            R1_reference_objective_effect=effect['R1_REFERENCE'],
            current_effect_aligned_with_desired=float(targetdir*effect['CURRENT_R2_WEIGHT']),
            aux_effect_aligned_with_desired=float(targetdir*effect['AUX_TOTAL']),total_effect_aligned_with_desired=float(targetdir*effect['R2_TOTAL']),
            effect_sum_residual=residual,observed_R2_minus_R1_score=observed_delta,
            saved_parameter_displacement_dot_input=delta_exact,displacement_FP32_residual=observed_delta-delta_exact,
            unit_step_not_actual_Adam=True)
        projections.append(row)
        for k in range(109):
            all_source_effects.append(dict(state=state,target_record_id=rid,target_gain=targetdir,source_record_id=str(ids[k]),source_action=str(names[k]),source_gain=int(y[k]),
                source_pair_weight=float(w[k]),source_is_same_record=bool(ids[k]==rid),
                analytical_unit_GD_score_effect=float(-v@per[k]),
                precision='FP64 analytic per-action attribution, checked against aggregate nativeFP32 gradients'))
    assert before==hashlib.sha256(theta.detach().numpy().tobytes()).hexdigest() and theta.grad is None
    checks.append(dict(state=state,parameters_unchanged=True,parameter_grad_storage_None=True,actual_model_instances=0,
        weighted_R2_loss=float(lossvec.sum().detach()),native_vs_saved_parameter_values_exact=True))

wc('fixed_state_gradient_norms.csv',norms);wc('current_aux_gradient_cosines.csv',cosines)
wc('five_case_local_score_projections.csv',projections);wc('all109_source_action_effects_per_case.csv',all_source_effects)
with (O/'fixed_state_gradient_vectors.npz').open('xb') as f:np.savez_compressed(f,**vectors)
wj('review_receipt.json',dict(state='PASS_SAVED_STATE_NATIVE_FP32_GRADIENT_AUDIT',fixed_states=checks,
    precision='CPU FP32 cached-readout path, not CUDA BF16 upstream replay',
    independent_FP64_analytic_max_error=max_native_analytic,group_sum_max_error=max_sum_error,
    five_case_roles_verified=True,loss_sources_identical_to_precommitted_training=True,
    parameter_updates=0,optimizers=0,original_model_forward=0,selector_module_instances=0,autograd_calls=AUTOGRAD_CALLS,
    gradient_storage_None=True,no_Test=True,no_DEV79=True,no_internal122_gradients=True,
    historical_Adam_causality='NOT_RECONSTRUCTED; no optimizer moments in this audit input',
    no_weights_or_rules_changed=True))
for p,v in READS.items():assert h(p)==v,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=v,SHA256_after=h(p),unchanged=True) for p,v in READS.items()])
wj('execution_log.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-T,
    command='D:/python/python.exe <new independent directory>/audit_fixed_state_gradients.py',
    read_files=[str(p) for p in READS],aborted_turn_check='No active Python process or pre-existing matching gradient audit found',
    tensor_readout_states=2,autograd_calls=AUTOGRAD_CALLS,optimizer_instances=0,training_updates=0,
    original_model_forward=0,internal122_new_evaluation=False,DEV79=False,Test=False,GPU=False,no_auto_followup=True))
print(json.dumps({'cases':cases,'mass':mass,'cosines':cosines,'projections':projections,'native_analytic_error':max_native_analytic},ensure_ascii=True,indent=2))
