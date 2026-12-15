"""Existing fit488 output-action pairs only. No model, fit, optimizer or new route grid."""
from pathlib import Path
from collections import Counter
import csv,hashlib,importlib.util,json,sys,time
from datetime import datetime,timezone
import numpy as np

O=Path(__file__).resolve().parent;B=O.parent;P=B/'route_l2d_fixed_action_screen_20261115';D=B/'route_l2d_action_boundary_coverage_20261115'
T=time.perf_counter();READS={};CN=['no_amd','dry_amd','pcv','wet_amd']
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p)
    if p not in READS:READS[p]=h(p)
    return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def zj(p,keys=None):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in (z.files if keys is None else keys)}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    fields=list(rr[0]);assert all(set(r)==set(fields) for r in rr)
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def manifest(p):
    v={}
    for line in reg(p).read_text(encoding='utf-8').splitlines():
        sh,name=line.split('  ',1);v[str(Path(name).resolve())]=sh
    return v
mp=manifest(P/'SHA256SUMS.txt');md=manifest(D/'SHA256SUMS.txt')
def checked(p,m=mp):
    p=reg(p);assert h(p)==m[str(p.resolve())],p;return p
c=rj(checked(P/'protocol.json'));done=rj(checked(P/'run/completed.json'));assert done['updates']==200
wj('protocol.json',dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    scope='Transferability of existing CFP/OCT output actions as supplementary fit-only supervision',
    deployment_action_unchanged='PROTECTED_ANCHOR versus fixed SCORES_PLUS_CLS_RAW',
    supplementary_actions=['existing CFP_scores vector','existing corrected_OCT_scores vector'],
    action_choice_reason='Already declared two branch outputs; no new weights, temperatures or grids',
    previously_known_counts='CFP25 helpful47 harmful, OCT1 helpful10 harmful; this audit examines transfer and duplicate records',
    data='Compute only on locked fit488; internal122 and79/Test arrays not evaluated',
    comparison=['source action gain versus actual fixed-candidate gain','predicted transition and route direction','same-case endpoint magnitude and class changes','record duplication and supervision object consistency'],
    no_new_prediction_policy=True,no_training=True,no_new_threshold=True,no_action_weight_fitting=True,no_auto_followup=True))

d=zj(checked(c['sources']['prepared']),['record_ids','labels','fit_indices','CFP_scores','corrected_OCT_scores'])
ix=d['fit_indices'];assert len(ix)==488
ids=d['record_ids'][ix];y=d['labels'][ix];f=d['CFP_scores'][ix];o=d['corrected_OCT_scores'][ix]
z=zj(checked(c['sources']['fit488']));assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
a=z['PROTECTED_ANCHOR_logits'];real=z['SCORES_PLUS_CLS_RAW_logits'];g0=z['PROTECTED_ANCHOR_route'];gr=z['SCORES_PLUS_CLS_RAW_route']
assert len(set(ids))==488

helper=checked(D/'describe_saved_action.py',md)
with (O/'describe_action_snapshot.py').open('xb') as file:file.write(helper.read_bytes())
spec=importlib.util.spec_from_file_location('action_descriptor_snapshot',O/'describe_action_snapshot.py');helpermod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helpermod;spec.loader.exec_module(helpermod)
gf=np.tile(np.array([1.,0.],np.float32),(488,1));go=np.tile(np.array([0.,1.],np.float32),(488,1))
actions={'CURRENT_FIXED_CANDIDATE':(real,gr),'SUPPLEMENT_CFP_OUTPUT':(f,gf),'SUPPLEMENT_OCT_OUTPUT':(o,go)}
# Source endpoints are already existing branch vectors, not outputs of a new model.
assert np.array_equal(f,(np.stack((f,o),1)*gf[:,:,None]).sum(1,dtype=np.float32))
assert np.array_equal(o,(np.stack((f,o),1)*go[:,:,None]).sum(1,dtype=np.float32))
ap=a.argmax(1);rp=real.argmax(1);b0=ap==y;rg=(rp==y).astype(int)-b0.astype(int)
rows=[];summaries=[];cross=Counter();transition=Counter();payload=[]
descriptor_names=None;source_pref_records=set();real_pref_records=set(ids[rg!=0]);single_risk=[]
for name,(out,route) in actions.items():
    q=helpermod.describe(a,out,f,o,g0,route)
    gain=(out.argmax(1)==y).astype(int)-b0.astype(int)
    pref=gain!=0
    summaries.append(dict(action_name=name,records=488,helpful=int((gain==1).sum()),harmful=int((gain==-1).sum()),
        ties=int((gain==0).sum()),preferences=int(pref.sum()),unique_preference_records=len(set(ids[pref])),
        is_deployment_candidate=name=='CURRENT_FIXED_CANDIDATE',is_new_independent_cases=False))
    if name!='CURRENT_FIXED_CANDIDATE':source_pref_records.update(str(v) for v in ids[pref])
    for j,rid in enumerate(ids):
        source_gain=int(gain[j]);real_gain=int(rg[j]);pred=int(out[j].argmax());real_delta=float(gr[j,0]-g0[j,0]);source_delta=float(route[j,0]-g0[j,0])
        same_direction=(np.sign(source_delta)==np.sign(real_delta))
        row=dict(action_name=name,record_id=str(rid),true_label=int(y[j]),true_class=CN[y[j]],
            anchor_pred=CN[ap[j]],action_pred=CN[pred],fixed_candidate_pred=CN[rp[j]],
            anchor_correct=bool(b0[j]),action_correct=bool(pred==y[j]),fixed_candidate_correct=bool(rp[j]==y[j]),
            action_gain=source_gain,fixed_candidate_gain=real_gain,
            loss_keep=int(not b0[j]),loss_adopt=int(pred!=y[j]),
            has_unique_preference=bool(source_gain),
            exact_same_candidate_logits_as_fixed=bool(np.array_equal(out[j],real[j])),
            same_predicted_transition_as_fixed=bool(pred==rp[j]),
            source_CFP_change=source_delta,fixed_CFP_change=real_delta,same_CFP_direction=bool(same_direction),
            source_CFP_change_absolute=float(abs(source_delta)),fixed_CFP_change_absolute=float(abs(real_delta)))
        for k,v in q.items():row['descriptor_'+k]=v[j].item()
        rows.append(row)
        if descriptor_names is None:descriptor_names=list(q)
        payload.append((str(rid),name,int(y[j]),int(source_gain),int(not b0[j]),int(pred!=y[j]),bool(source_gain),a[j],out[j],g0[j],route[j],np.array([q[k][j] for k in descriptor_names],float)))
        if name!='CURRENT_FIXED_CANDIDATE':
            cross[name,source_gain,real_gain]+=1
            if source_gain:transition[name,CN[ap[j]],CN[pred],source_gain]+=1
            if ap[j]==3 and pred==1 and source_gain:
                single_risk.append(dict(row))

assert summaries[0]['preferences']==26
assert summaries[1]['helpful']==25 and summaries[1]['harmful']==47
assert summaries[2]['helpful']==1 and summaries[2]['harmful']==10
assert len(source_pref_records)==82 and real_pref_records.issubset(source_pref_records)
assert len(single_risk)==1 and single_risk[0]['action_gain']==-1 and single_risk[0]['fixed_candidate_gain']==0
assert single_risk[0]['anchor_correct'] and single_risk[0]['action_name']=='SUPPLEMENT_OCT_OUTPUT'
source_rows=[r for r in rows if r['action_name']!='CURRENT_FIXED_CANDIDATE' and r['action_gain']!=0]
neutral_real=sum(r['fixed_candidate_gain']==0 for r in source_rows)
assert len(source_rows)==83 and neutral_real==57

crossrows=[dict(action_name=n,source_gain=s,fixed_candidate_gain=t,n=count,
    interpretation='same anchor makes nonzero gain sign depend on anchor correctness; sign agreement is not independent evidence of transfer')
    for (n,s,t),count in sorted(cross.items())]
transrows=[dict(action_name=n,from_class=a,to_class=b,action_gain=g,n=count) for (n,a,b,g),count in sorted(transition.items())]

# Descriptive effect/magnitude: no thresholds, model, weighting or best-source selection.
comparisons=[]
for name in ['SUPPLEMENT_CFP_OUTPUT','SUPPLEMENT_OCT_OUTPUT']:
    rr=[r for r in source_rows if r['action_name']==name]
    comparisons.append(dict(action_name=name,preference_actions=len(rr),
        fixed_candidate_also_has_preference=sum(r['fixed_candidate_gain']!=0 for r in rr),
        fixed_candidate_tie=sum(r['fixed_candidate_gain']==0 for r in rr),
        same_predicted_transition_as_fixed=sum(r['same_predicted_transition_as_fixed'] for r in rr),
        same_exact_action_logits=sum(r['exact_same_candidate_logits_as_fixed'] for r in rr),
        same_CFP_direction=sum(r['same_CFP_direction'] for r in rr),
        source_abs_change_min=min(r['source_CFP_change_absolute'] for r in rr),
        source_abs_change_median=float(np.median([r['source_CFP_change_absolute'] for r in rr])),
        source_abs_change_max=max(r['source_CFP_change_absolute'] for r in rr),
        actual_candidate_abs_change_on_same_cases_median=float(np.median([r['fixed_CFP_change_absolute'] for r in rr])),
        source_route='endpoint1or0, candidate remains interior; not same action distribution'))

continuous=[k for k in descriptor_names if k not in ['from_class','to_class','decision_disagreement','branch_pair_sign_conflict','route_pair_margin_rounding_residual']]
ranges=[]
for field in continuous:
    source=np.array([r['descriptor_'+field] for r in source_rows],float)
    target=np.array([r['descriptor_'+field] for r in rows if r['action_name']=='CURRENT_FIXED_CANDIDATE' and r['action_gain']!=0],float)
    ranges.append(dict(field=field,source83_min=float(source.min()),source83_max=float(source.max()),source83_median=float(np.median(source)),
        fixed26_min=float(target.min()),fixed26_max=float(target.max()),fixed26_median=float(np.median(target)),
        caution='coordinate range overlap is not joint-domain match or calibrated-risk transfer'))

wc('fit488_all1464_action_pairs.csv',rows);wc('action_source_counts.csv',summaries)
wc('source_vs_fixed_gain_cross_table.csv',crossrows);wc('source_transition_counts.csv',transrows)
wc('source_effect_comparison.csv',comparisons);wc('source_fixed_coordinate_ranges.csv',ranges)
wc('wet_to_dry_training_risk_case.csv',single_risk)

# Raw complete information, not a final feature set or approved training set.
with (O/'fit488_raw_action_pairs_NOT_TRAINED.npz').open('xb') as ffile:
    np.savez_compressed(ffile,record_ids=np.array([p[0] for p in payload]),action_names=np.array([p[1] for p in payload]),
        labels=np.array([p[2] for p in payload]),gains=np.array([p[3] for p in payload]),
        loss_keep=np.array([p[4] for p in payload]),loss_adopt=np.array([p[5] for p in payload]),preference_mask=np.array([p[6] for p in payload]),
        anchor_logits=np.stack([p[7] for p in payload]),action_logits=np.stack([p[8] for p in payload]),
        anchor_routes=np.stack([p[9] for p in payload]),action_routes=np.stack([p[10] for p in payload]),
        raw_descriptors=np.stack([p[11] for p in payload]),descriptor_names=np.array(descriptor_names),
        class_order=np.array(CN))
wj('transfer_summary.json',dict(
    source_preference_pairs=83,source_preference_unique_record_ids=82,
    current_preference_record_ids=26,new_record_ids_for_action_supervision=56,
    union_current_plus_source_preference_pairs=109,union_preference_unique_record_ids=82,
    source_preferences_where_fixed_candidate_is_tie=57,
    source_preferences_where_fixed_candidate_has_nonzero_gain=26,
    same_nonzero_gain_sign_is_tautological_given_anchor='For b0=1 any nonzero gain is-1; b0=0 any nonzero gain is+1; cannot claim successful transfer from sign agreement',
    zero_label_differs_across_same_case_actions=True,
    source_wet_to_dry_risk_records=1,
    source_risk_current_candidate='No correctness change, remains correct wet; source endpoint risk cannot be relabeled onto fixed candidate',
    source_domains='Same feature/head/label source, different action magnitude and categorical route endpoints',
    new_independent_cases=0,new_patients=0,new_original_model_predictions=0,
    existing_correctness_supervision_reorganized_not_new_clinical_information=True,
    decision='SUPPLEMENTARY_SUPERVISION_EXISTS_BUT_NO_DIRECT_TARGET_TRANSFER; candidate-conditioned construction needed before any fitting',
    no_training=True,no_change_to_deployment_candidate=True))

# Independent row/count and stored cost checks.
for r in rows:
    assert r['action_gain']==r['loss_keep']-r['loss_adopt']
    assert r['loss_keep']==int(not r['anchor_correct']) and r['loss_adopt']==int(not r['action_correct'])
    assert r['has_unique_preference']==(r['loss_keep']!=r['loss_adopt'])
    if r['action_gain']!=0:assert r['action_gain']==(1 if not r['anchor_correct'] else -1)
assert sum(r['has_unique_preference'] for r in rows)==109 and len(rows)==1464
assert len({r['record_id'] for r in rows if r['has_unique_preference']})==82
for p,v in READS.items():assert h(p)==v,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=v,SHA256_after=h(p),unchanged=True) for p,v in READS.items()])
wj('review_receipt.json',dict(state='PASS_FIT_ONLY_ACTION_TRANSFER_ARITHMETIC',
    same488_ids_labels_source_verified=True,endpoint_vectors_equal_existing_branch_outputs=True,
    source83pairs82records_verified=True,current26covered=True,new56record_ids_not_independent_cases=True,
    raw_payload1464rows109preferences=True,source57neutral_fixed_outcomes_verified=True,
    same_case_cost_labels_consistent=True,nonzero_sign_agreement_not_overclaimed=True,
    true_labels_never_input_to_descriptor=True,no_new_source_evaluated_on_internal122=True,
    original_files_unchanged=True,no_model_forward=True,no_training=True,no_Test=True,no_DEV79=True))
wj('execution_log.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-T,
    command='D:/python/python.exe <new independent directory>/audit_supplemental_transfer.py',
    read_files=[str(p) for p in READS],
    scope='fit488 only, source container has610 records but only locked fit indices used for computation',
    model_forward=0,selector_forward=0,autograd=0,optimizers=0,training_updates=0,new_weight_grid=0,
    internal122_new_actions_evaluated=False,DEV79=False,Test=False,GPU=False,
    source_endpoints_not_deployed=True,no_auto_followup=True))
print(json.dumps({'source_counts':summaries,'effect_comparison':comparisons,'risk_case':single_risk,'summary':json.loads((O/'transfer_summary.json').read_text())},ensure_ascii=True,indent=2))
