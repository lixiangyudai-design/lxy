from pathlib import Path
from collections import Counter
import csv,hashlib,json,time
from datetime import datetime,timezone
import numpy as np
from candidate_input import H,raw_view,probabilities,fit_reference_scaling,normalize,CLASS_ORDER

O=Path(__file__).resolve().parent;B=O.parent;P=B/'route_l2d_fixed_action_screen_20261115';S=B/'route_l2d_supplemental_action_transfer_audit_20261115'
T=time.perf_counter();READS={}
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p)
    if p not in READS:READS[p]=h(p)
    return p
def readj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def load(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def manifest(p):
    v={}
    for line in reg(p).read_text(encoding='utf-8').splitlines():
        sh,name=line.split('  ',1);v[str(Path(name).resolve())]=sh
    return v
mp=manifest(P/'SHA256SUMS.txt');ms=manifest(S/'SHA256SUMS.txt')
def checked(p,m=mp):
    p=reg(p);assert h(p)==m[str(p.resolve())],p;return p
c=readj(checked(P/'protocol.json'));done=readj(checked(P/'run/completed.json'))
summary=readj(checked(S/'transfer_summary.json',ms))
assert done['updates']==200 and summary['union_current_plus_source_preference_pairs']==109
proto=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    phase='Preparation and zero-update check only; no training execution script or optimizer in this phase',
    question='Does candidate-conditioned input help versus case-only input; separately, does supplementary action supervision help?',
    deployment_actions=c['actions'],
    input='3 orthonormal contrasts of all4 anchor Softmax probabilities +3 contrasts of all4 candidate probabilities +anchor CFP weight+candidate CFP weight',
    input_dim=8,head='same saved architecture Linear8to1+bias,9zero-initialized parameters',
    contrasts='fixed Helmert4x3, fixed class order, no selected class or random projection',
    scaling='fit488 current-fixed-candidate mean/std only; same scaler for R1 and R2, no internal statistics; floor1e-6 inherited preparation convention',
    arms={
        'R0':'Reuse completed case-only8D/26preferences/200updates result; no rerun',
        'R1':'new candidate-conditioned8D; original26 preferences only',
        'R2':'same new8D; current+supplementary109preferences,82recordIDs'},
    objective='sum per-pair fixed weight*softplus(-gain*score); exactly-one-correct only; ties not assigned a fake winner',
    weights='Preserve original positive12/26 and negative14/26 mass; distribute each mass equally over distinct recordIDs of that sign, then equally over their preference actions. R1 equals1/26 per row.',
    evaluation_policy='same score>0 action adoption on all records, ties keep; do not also add disagreement-only triggering in this contrast',
    planned_seed=0,planned_optimizer=c['optimizer'],planned_updates_per_new_arm=200,
    planned_new_fits=2,planned_total_new_updates=400,
    validation='Both arms fixed terminal only; no best/intermediate selection, threshold fitting, source weights search or retry',
    protection_contract=str(c['sources']['contract']),protection_contract_SHA256=c['source_SHA256'][c['sources']['contract']],
    observed114_reference='Must report relative to prior114 and its4corrections/1harm; fewer than114 does not retain that observed classification gain. That failed-protection endpoint is not reclassified as accepted baseline.',
    additional_development_bar='Any claim of retaining observed correction gain requires>=114 as well as all original protectedID/overall/class floors; a classification improvement requires net gain, not AP alone',
    mechanism_interpretation='R1-R0 compares input families; R2-R1 compares expanded supervision under same new input/weighting rule; no guarantee of identical effective function complexity',
    limits=['upstream saw610','candidate postfit labels optimistic','internal122 reused','source endpoints differ from interior deployment candidate','affine head can still exploit class priors, not verified reliability'],
    no_training_now=True,no_original_model_forward=True,no_autograd_now=True,no_GPU=True,no_DEV79=True,no_Test=True,no_auto_followup=True)
wj('matched_protocol.json',proto)

d=load(checked(c['sources']['prepared']));fit=d['fit_indices'];hold=d['internal_indices']
assert len(fit)==488 and len(hold)==122 and set(fit).isdisjoint(hold)
n=610;anchor=d['anchor_logits'].copy();cand=np.empty_like(anchor);g0=d['anchor_route'].copy();g1=np.empty_like(g0)
for subset,idx in [('fit488',fit),('internal122',hold)]:
    z=load(checked(c['sources'][subset]));assert np.array_equal(z['record_ids'],d['record_ids'][idx]) and np.array_equal(z['labels'],d['labels'][idx])
    assert np.array_equal(z['PROTECTED_ANCHOR_logits'],anchor[idx]) and np.array_equal(z['PROTECTED_ANCHOR_route'],g0[idx])
    cand[idx]=z['SCORES_PLUS_CLS_RAW_logits'];g1[idx]=z['SCORES_PLUS_CLS_RAW_route']
raw=raw_view(anchor,cand,g0,g1);mean,scale=fit_reference_scaling(raw,fit);view=normalize(raw,mean,scale)
assert np.allclose(H.T@H,np.eye(3),rtol=0,atol=8*np.finfo(float).eps)
assert np.allclose(H.T@np.ones(4),0,rtol=0,atol=8*np.finfo(float).eps)
roundtrip=0.
for z in [anchor,cand]:
    p=probabilities(z);recovered=(p@H)@H.T+.25
    roundtrip=max(roundtrip,float(np.abs(recovered-p).max()))
assert roundtrip<8*np.finfo(float).eps
assert np.array_equal(mean,raw[fit].mean(0)) and np.array_equal(scale,np.maximum(raw[fit].std(0),1e-6))
payload=load(checked(S/'fit488_raw_action_pairs_NOT_TRAINED.npz',ms))
assert len(payload['record_ids'])==1464 and payload['preference_mask'].sum()==109
assert set(payload['record_ids'])==set(d['record_ids'][fit])
raw_pairs=raw_view(payload['anchor_logits'],payload['action_logits'],payload['anchor_routes'],payload['action_routes'])
pair_view=normalize(raw_pairs,mean,scale)
current=payload['action_names']=='CURRENT_FIXED_CANDIDATE'
assert current.sum()==488 and np.array_equal(payload['record_ids'][current],d['record_ids'][fit])
assert np.array_equal(pair_view[current],view[fit])
r1mask=current&payload['preference_mask'];r2mask=payload['preference_mask'];assert r1mask.sum()==26 and r2mask.sum()==109
for k in ['record_ids','labels']:
    assert len(set(payload[k]))>0
assert (payload['gains'][r1mask]==1).sum()==12 and (payload['gains'][r1mask]==-1).sum()==14

def fixed_weights(mask):
    ids=payload['record_ids'][mask];gain=payload['gains'][mask]
    counts=Counter(ids);sign={str(r):int(g) for r,g in zip(ids,gain)}
    assert all(sign[str(r)]==g for r,g in zip(ids,gain))
    ns={s:len({str(r) for r,g in zip(ids,gain) if g==s}) for s in [-1,1]}
    mass={1:12/26,-1:14/26}
    w=np.array([mass[int(g)]/ns[int(g)]/counts[r] for r,g in zip(ids,gain)],float)
    assert abs(w.sum()-1)<1e-14
    assert abs(w[gain==1].sum()-12/26)<1e-14 and abs(w[gain==-1].sum()-14/26)<1e-14
    return w,ns,counts
w1,ns1,dup1=fixed_weights(r1mask);w2,ns2,dup2=fixed_weights(r2mask)
assert np.allclose(w1,1/26,rtol=0,atol=1e-16)
assert ns1=={1:12,-1:14} and ns2=={1:26,-1:56}
assert abs(float((-0.5*w1*payload['gains'][r1mask]).sum())-float((-0.5*w2*payload['gains'][r2mask]).sum()))<1e-14

out=O/'prepared';out.mkdir(exist_ok=False)
with (out/'current_candidate_views_ZERO_UPDATE.npz').open('xb') as f:
    np.savez_compressed(f,record_ids=d['record_ids'],fit_indices=fit,internal_indices=hold,
        R0_case_only=d['SCORES_PLUS_CLS'],R1_R2_candidate_conditioned=view,raw_view=raw,anchor_logits=anchor,fixed_candidate_logits=cand)
with (out/'training_views_NOT_TRAINED.npz').open('xb') as f:
    np.savez_compressed(f,R1_inputs=pair_view[r1mask],R1_gains=payload['gains'][r1mask],R1_weights=w1,R1_record_ids=payload['record_ids'][r1mask],R1_action_names=payload['action_names'][r1mask],
        R2_inputs=pair_view[r2mask],R2_gains=payload['gains'][r2mask],R2_weights=w2,R2_record_ids=payload['record_ids'][r2mask],R2_action_names=payload['action_names'][r2mask],
        R2_is_current_candidate=current[r2mask],all_action_inputs=pair_view,all_action_anchor_logits=payload['anchor_logits'],all_action_candidate_logits=payload['action_logits'])
with (out/'fixed_scaling_NOT_TRAINED_WEIGHTS.npz').open('xb') as f:np.savez_compressed(f,Helmert=H,fit_mean=mean,fit_scale=scale,fit_indices=fit)

weightrows=[];ranks=[]
for arm,mask,weights,ns,dups in [('R1',r1mask,w1,ns1,dup1),('R2',r2mask,w2,ns2,dup2)]:
    ids=payload['record_ids'][mask];gain=payload['gains'][mask];acts=payload['action_names'][mask]
    for rid,g,a,w in zip(ids,gain,acts,weights):weightrows.append(dict(arm=arm,record_id=str(rid),action_name=str(a),gain=int(g),same_record_actions=dups[rid],pair_weight=float(w),source='fit488 only'))
    X=pair_view[mask].astype(float);matrix=np.column_stack((X,np.ones(len(X))));sv=np.linalg.svd(matrix,compute_uv=False)
    ranks.append(dict(arm=arm,rows=len(X),unique_record_ids=len(set(ids)),parameter_scalars=9,numerical_design_rank=int(np.linalg.matrix_rank(matrix)),
        singular_values=sv.tolist(),positive_target_weight=float(weights[gain==1].sum()),negative_target_weight=float(weights[gain==-1].sum()),
        current_candidate_weight=float(weights[acts=='CURRENT_FIXED_CANDIDATE'].sum())))
X=d['SCORES_PLUS_CLS'][fit].astype(float);ranks.append(dict(arm='R0_historical_current_fit488',rows=488,unique_record_ids=488,parameter_scalars=9,
    numerical_design_rank=int(np.linalg.matrix_rank(np.column_stack((X,np.ones(len(X)))))),singular_values=np.linalg.svd(np.column_stack((X,np.ones(len(X)))),compute_uv=False).tolist(),
    positive_target_weight=12/26,negative_target_weight=14/26,current_candidate_weight=1.0))
wc('per_action_fixed_training_weights.csv',weightrows);wj('design_rank_and_loss_mass.json',ranks)
wj('preparation_receipt.json',dict(state='PREPARED_MATCHED_CANDIDATE_INPUTS_NOT_TRAINED',
    feature_dim=8,head_parameter_scalars=9,all610_record_IDs_aligned=True,
    probability_roundtrip_max_error=roundtrip,
    fixed_scaling_fit488_current_only=True,same_scaler_for_both_new_arms=True,
    R1_preferences=26,R2_preferences=109,R2_unique_records=82,
    target_prior_fixed=dict(helpful=12/26,harmful=14/26),duplicates_weighted_per_record=True,
    sample_types_are_not_new_independent_cases=True,raw_field_search=False,
    no_candidate_deployment_change=True,no_trigger_policy_change=True,
    planned_new_fits=2,planned_updates_per_arm=200,actual_new_fits=0,actual_updates=0,
    model_instantiation_this_script=False,zero_head_runtime_check='SEPARATE_STEP_PENDING',
    source_SHA256={str(p):v for p,v in READS.items()}))
for p,v in READS.items():assert h(p)==v,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=v,SHA256_after=h(p),unchanged=True) for p,v in READS.items()])
# Copy the byte-identical existing architecture, avoiding writes to old pycache.
with (O/'selector_snapshot.py').open('xb') as f:f.write(checked(P/'selector.py').read_bytes())
wj('execution_preparation.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-T,
    command='D:/python/python.exe <new directory>/prepare_matched_views.py',
    original_model_forward=0,selector_forward=0,autograd=0,optimizer_instances=0,updates=0,
    internal_labels_used_for_fitting=False,internal_new_metrics=False,DEV79=False,Test=False,no_auto_followup=True))
print(json.dumps({'state':'PREPARED','dimension':8,'probability_roundtrip_error':roundtrip,'R1_R2_designs':ranks,'actual_updates':0},ensure_ascii=True,indent=2))
