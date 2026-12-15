"""Post-hoc descriptive failure localization from existing arrays only.
No neural model import/forward, backward, fitting, parameter or threshold search.
"""
from pathlib import Path
from collections import Counter
import sys,json,csv,hashlib,time,importlib.util
sys.dont_write_bytecode=True
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,average_precision_score,roc_auc_score,confusion_matrix
H=Path(__file__).resolve().parent;R=H.parent;START=time.perf_counter();READS={}
CN=['no_amd','dry_amd','pcv','wet_amd']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):p=Path(p);READS[str(p)]=sha(p);return p
def npz(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def wj(n,d):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def prob(z):
    e=np.exp(z.astype(float)-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
def margin(z,y):
    a=z.astype(float).copy();a[np.arange(len(y)),y]=-np.inf
    return z[np.arange(len(y)),y].astype(float)-a.max(1)
def metric(z,y):
    p=prob(z);pred=z.argmax(1);pp,rr,ff,n=precision_recall_fscore_support(y,pred,labels=range(4),zero_division=0)
    cm=confusion_matrix(y,pred,labels=range(4));tn=len(y)-cm.sum(0)-cm.sum(1)+cm.diagonal();sp=tn/(len(y)-cm.sum(1))
    return dict(correct=int((pred==y).sum()),accuracy=float((pred==y).mean()),mAP=float(np.mean([average_precision_score(y==k,p[:,k]) for k in range(4)])),
        mAUC=float(np.mean([roc_auc_score(y==k,p[:,k]) for k in range(4)])),Macro_Precision=float(pp.mean()),Macro_Recall=float(rr.mean()),Macro_F1=float(ff.mean()),
        mS2=float(np.divide(2*rr*sp,rr+sp,out=np.zeros(4),where=(rr+sp)>0).mean()),recall=rr.tolist(),F1=ff.tolist(),precision=pp.tolist(),support=n.tolist(),cm=cm.tolist())
def select(z,ix):
    # Only record-level arrays needed for this descriptive stage table.
    return {k:v[ix] for k,v in z.items() if len(v)==len(z['ids'])}
reg(__file__)
source=R/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
on=npz(source/'MSRA_ON_train610.npz');off=npz(source/'MSRA_OFF_train610.npz')
testdir=R/'ei_formal_Test_fixed8_20261116'
ton=npz(testdir/'verified_download/Test_MSRA_ON.npz');tof=npz(testdir/'verified_download/Test_MSRA_OFF.npz')
split=rj(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json')
fit=np.array(split['fit_indices']);inside=np.array(split['holdout_indices'])
contexts={};arrays={}
for sub,ix in [('fit488',fit),('internal122',inside)]:
    a=npz(R/f'ei_current_three_module_factorial_batchfixed_20261116/{sub}_all8_predictions.npz')
    ep=npz(R/f'route_l2d_candidate_conditioned_screen_20261115/run/{sub}_predictions.npz')
    for b in [a,ep]:assert np.array_equal(b['record_ids'],on['ids'][ix]) and np.array_equal(b['labels'],on['labels'][ix])
    assert np.array_equal(a['M111_logits'],ep['R2_logits'])
    contexts[sub]=dict(ids=a['record_ids'],y=a['labels'],counts=on['counts'][ix],stages={
        'EI_single':a['M000_logits'],'MSRA_single':a['M100_logits'],'MSRA_mean':on['native_mean_logits'][ix],
        'M2_median':a['M110_logits'],'M3_anchor':ep['anchor_logits'],'M3_RAW':ep['candidate_logits'],'M3_final':a['M111_logits']},
        selector_score=ep['R2_score'],adopt=ep['R2_adopt'])
    arrays[sub]=(select(on,ix),select(off,ix))
t=npz(testdir/'results/all8_predictions_with_labels.npz');ep=npz(testdir/'results/M111_action_endpoints.npz')
assert np.array_equal(t['record_ids'],ton['ids']) and np.array_equal(ep['record_ids'],ton['ids'])
contexts['Test79']=dict(ids=ton['ids'],y=ton['labels'],counts=ton['counts'],stages={
    'EI_single':t['M000_logits'],'MSRA_single':t['M100_logits'],'MSRA_mean':ton['native_mean_logits'],
    'M2_median':t['M110_logits'],'M3_anchor':ep['anchor_logits'],'M3_RAW':ep['candidate_logits'],'M3_final':t['M111_logits']},
    selector_score=ep['selector_score'],adopt=ep['adopt'])
arrays['Test79']=(ton,tof)
val=npz(R/'ei_oct_centered_median_live_verify_20261104/verified_download/live_outputs.npz')
state=rj(R/'ei_oct_centered_median_live_verify_20261104/verified_download/frozen_state_check.json')
assert state['before']==state['after']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
assert not set(val['ids'])&set(ton['ids']) and not set(ton['ids'])&set(on['ids'])
contexts['dev79']=dict(ids=val['ids'],y=val['labels'],counts=val['counts'],stages={'MSRA_single':val['single'],'MSRA_mean':val['mean'],'M2_median':val['median']})

overall=[];byclass=[];grouped=[];stageflips=[];ledger=[];allm={}
edges=[('EI_single','MSRA_single'),('MSRA_single','MSRA_mean'),('MSRA_mean','M2_median'),('M2_median','M3_anchor'),('M3_anchor','M3_RAW'),('M3_anchor','M3_final'),('M3_RAW','M3_final')]
edge_rows=[]
for sub,d in contexts.items():
    y=d['y'];ids=d['ids'];assert len(set(ids))==len(y)
    for stage,z in d['stages'].items():
        assert z.shape==(len(y),4) and np.isfinite(z).all()
        m=metric(z,y);allm[sub,stage]=m
        overall.append(dict(subset=sub,stage=stage,records=len(y),**{k:v for k,v in m.items() if not isinstance(v,list)}))
        for k,cn in enumerate(CN):byclass.append(dict(subset=sub,stage=stage,class_name=cn,n=m['support'][k],correct=m['cm'][k][k],precision=m['precision'][k],recall=m['recall'][k],F1=m['F1'][k],confusion_row=json.dumps(m['cm'][k])))
        for name,mask in [('K1',d['counts']==1),('K2',d['counts']==2),('K_ge3',d['counts']>=3)]:
            if mask.any():grouped.append(dict(subset=sub,stage=stage,OCT_group=name,n=int(mask.sum()),correct=int((z.argmax(1)[mask]==y[mask]).sum())))
    for before,after in edges:
        if before not in d['stages'] or after not in d['stages']:continue
        z0=d['stages'][before];z1=d['stages'][after];p0=z0.argmax(1);p1=z1.argmax(1)
        corr=(p0!=y)&(p1==y);harm=(p0==y)&(p1!=y)
        edge_rows.append(dict(subset=sub,before=before,after=after,corrected=int(corr.sum()),new_errors=int(harm.sum()),net_correct=int(corr.sum()-harm.sum()),changed_labels=int((p0!=p1).sum())))
        for j in np.flatnonzero(p0!=p1):stageflips.append(dict(subset=sub,before=before,after=after,record_id=str(ids[j]),true_class=CN[y[j]],prediction_before=CN[p0[j]],prediction_after=CN[p1[j]],corrected=bool(corr[j]),new_error=bool(harm[j]),margin_before=float(margin(z0,y)[j]),margin_after=float(margin(z1,y)[j])))
    for j,rid in enumerate(ids):
        row=dict(subset=sub,record_id=str(rid),true_class=CN[y[j]],OCT_count=int(d['counts'][j]))
        for s in ['EI_single','MSRA_single','MSRA_mean','M2_median','M3_anchor','M3_RAW','M3_final']:row[s]=CN[d['stages'][s][j].argmax()] if s in d['stages'] else 'NOT_AVAILABLE'
        ledger.append(row)
wc('stage_metrics.csv',overall);wc('stage_class_metrics.csv',byclass);wc('OCT_count_group_metrics.csv',grouped)
wc('stage_corrections_and_harms.csv',edge_rows);wc('changed_record_stage_trace.csv',stageflips);wc('all_record_stage_predictions.csv',ledger)

# Exact algebraic decomposition, NOT fitted model weights or a causal estimate.
decomposition=[];f1parts=[]
for stage in contexts['internal122']['stages']:
    m0=allm['internal122',stage];m1=allm['Test79',stage]
    pi0=np.array(m0['support'])/122;pi1=np.array(m1['support'])/79;r0=np.array(m0['recall']);r1=np.array(m1['recall'])
    mix=float((pi1-pi0)@r0);within=float(pi1@(r1-r0));obs=m1['accuracy']-m0['accuracy']
    assert abs(mix+within-obs)<1e-14
    decomposition.append(dict(stage=stage,internal_accuracy=m0['accuracy'],Test_accuracy=m1['accuracy'],observed_change_pp=100*obs,
        class_composition_term_pp=100*mix,within_class_recall_term_pp=100*within,internal_recalls_with_Test_composition=float(pi1@r0),causal_interpretation=False))
    for k,cn in enumerate(CN):f1parts.append(dict(stage=stage,class_name=cn,internal_F1=m0['F1'][k],Test_F1=m1['F1'][k],contribution_to_macro_F1_change_pp=25*(m1['F1'][k]-m0['F1'][k])))
wc('accuracy_gap_algebraic_decomposition.csv',decomposition);wc('Macro_F1_gap_by_class.csv',f1parts)

# Selective action performance on the actual fixed two endpoints only.
selection=[];choicecases=[]
for sub,d in contexts.items():
    if 'adopt' not in d:continue
    y=d['y'];a=d['stages']['M3_anchor'];c=d['stages']['M3_RAW'];f=d['stages']['M3_final'];ad=d['adopt'];score=d['selector_score'];ap=a.argmax(1);cp=c.argmax(1);fp=f.argmax(1)
    assert np.array_equal(f,np.where(ad[:,None],c,a))
    helpful=(ap!=y)&(cp==y);harm=(ap==y)&(cp!=y);both=(ap!=y)&(cp!=y);mask=helpful|harm
    auc=float(roc_auc_score(helpful[mask],score[mask])) if len(set(helpful[mask]))==2 else None
    selection.append(dict(subset=sub,n=len(y),anchor_correct=int((ap==y).sum()),RAW_correct=int((cp==y).sum()),final_correct=int((fp==y).sum()),
        adopt_records=int(ad.sum()),RAW_helpful=int(helpful.sum()),RAW_harmful=int(harm.sum()),adopt_helpful=int((ad&helpful).sum()),adopt_harmful=int((ad&harm).sum()),
        missed_helpful=int((~ad&helpful).sum()),both_endpoints_wrong=int(both.sum()),fixed_endpoint_union_oracle_correct=int(((ap==y)|(cp==y)).sum()),
        final_changed_labels_vs_anchor=int((fp!=ap).sum()),selector_AUC_on_decisive_pairs=auc,decisive_records=int(mask.sum()),
        union_oracle_is_label_informed_not_deployable=True))
    for j in np.flatnonzero(mask):choicecases.append(dict(subset=sub,record_id=str(d['ids'][j]),true_class=CN[y[j]],anchor_prediction=CN[ap[j]],RAW_prediction=CN[cp[j]],
        RAW_helpful=bool(helpful[j]),RAW_harmful=bool(harm[j]),selector_score=float(score[j]),adopt=bool(ad[j]),final_prediction=CN[fp[j]]))
wc('M3_fixed_endpoint_selection_diagnostics.csv',selection);wc('M3_all_decisive_action_records.csv',choicecases)

# Cross-modal-interacted branch scores, never called independent unimodal evidence.
branchrows=[];marginrows=[];routeceil=[];cases=[]
helper=reg(R/'ei_current_three_module_factorial_batchfixed_20261116/interval_helpers.py')
spec=importlib.util.spec_from_file_location('fixed_interval_math',helper);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
for sub,(a,b) in arrays.items():
    y=a['labels'];n=len(y)
    for stage,cf,oc,route,fused in [('MSRA_single',a['single_CFP_logits'],a['single_OCT_logits'],a['single_route'],a['single_logits']),
          ('M2_median',a['CFP_logits'],a['corrected_OCT_logits'],a['route'],a['baseline_logits'])]:
        for k,cn in enumerate(CN):
            mask=y==k;fp=cf.argmax(1);op=oc.argmax(1);qp=fused.argmax(1)
            branchrows.append(dict(subset=sub,stage=stage,class_name=cn,n=int(mask.sum()),CFP_interacted_correct=int(((fp==y)&mask).sum()),OCT_interacted_correct=int(((op==y)&mask).sum()),
                both_branches_correct=int(((fp==y)&(op==y)&mask).sum()),both_branches_wrong=int(((fp!=y)&(op!=y)&mask).sum()),CFP_only_correct=int(((fp==y)&(op!=y)&mask).sum()),OCT_only_correct=int(((fp!=y)&(op==y)&mask).sum()),
                fused_correct=int(((qp==y)&mask).sum()),mean_OCT_route_weight=float(route[mask,1].mean()),
                median_CFP_true_margin=float(np.median(margin(cf,y)[mask])),median_OCT_true_margin=float(np.median(margin(oc,y)[mask]))))
    before=b['single_logits'];after=a['single_logits']
    for k,cn in enumerate(CN):
        mask=y==k;marginrows.append(dict(subset=sub,class_name=cn,n=int(mask.sum()),EI_median_true_margin=float(np.median(margin(before,y)[mask])),MSRA_median_true_margin=float(np.median(margin(after,y)[mask])),
            MSRA_increases_true_margin_records=int(((margin(after,y)>margin(before,y))&mask).sum()),MSRA_decreases_true_margin_records=int(((margin(after,y)<margin(before,y))&mask).sum())))
    base=a['baseline_logits'].argmax(1)
    for j in range(n):
        if base[j]==y[j]:continue
        valid=bool(mod.weight_interval(a['CFP_logits'][j],a['corrected_OCT_logits'][j],int(y[j]))[-1])
        routeceil.append(dict(subset=sub,record_id=str(a['ids'][j]),true_class=CN[y[j]],current_prediction=CN[base[j]],some_scalar_route_could_be_correct_in_exact_real_arithmetic=valid,
            diagnostic_only_no_weight_selected=True))
wc('classwise_interacted_branch_reliability.csv',branchrows);wc('MSRA_same_record_margin_changes.csv',marginrows);wc('route_feasibility_upper_bound_only.csv',routeceil)

# Explicit per-image score arithmetic for changed mean -> median Test records.
viewrows=[];median_cases=[]
dt=contexts['Test79'];y=ton['labels'];mean=ton['native_mean_logits'];median=ton['baseline_logits']
for j in np.flatnonzero(mean.argmax(1)!=median.argmax(1)):
    l,u=ton['offsets'][j:j+2];raw=ton['native_per_view_OCT_logits'][l:u].astype(float);centered=raw-raw.mean(1,keepdims=True)
    true=int(y[j]);comp=int(median[j].argmax())
    row=dict(record_id=str(ton['ids'][j]),true_class=CN[true],mean_prediction=CN[mean[j].argmax()],median_prediction=CN[comp],OCT_count=int(ton['counts'][j]),
        OCT_route_weight=float(ton['route'][j,1]),native_mean_OCT_true_vs_new_prediction_gap=float(ton['OCT_mean_logits'][j,true]-ton['OCT_mean_logits'][j,comp]),
        corrected_OCT_true_vs_new_prediction_gap=float(ton['corrected_OCT_logits'][j,true]-ton['corrected_OCT_logits'][j,comp]),
        mean_final_true_vs_new_prediction_gap=float(mean[j,true]-mean[j,comp]),median_final_true_vs_new_prediction_gap=float(median[j,true]-median[j,comp]))
    median_cases.append(row)
    for slot in range(u-l):
        vr=dict(record_id=str(ton['ids'][j]),OCT_path=str(ton['OCT_paths'][l+slot]),sorted_slot=slot,true_class=CN[true],OCT_interacted_prediction=CN[raw[slot].argmax()],true_vs_competitor_gap=float(raw[slot,true]-raw[slot,comp]))
        for k,cn in enumerate(CN):vr['native_'+cn]=float(raw[slot,k]);vr['centered_'+cn]=float(centered[slot,k])
        viewrows.append(vr)
if median_cases:wc('Test_mean_to_median_changed_records.csv',median_cases);wc('Test_changed_bag_per_image_scores.csv',viewrows)

# Frozen selector input coverage, descriptive min/max only, no threshold selection.
prep=npz(R/'route_l2d_candidate_conditioned_preparation_20261115/prepared/current_candidate_views_ZERO_UPDATE.npz')
trained=npz(R/'route_l2d_candidate_conditioned_preparation_20261115/prepared/training_views_NOT_TRAINED.npz')
scaling=npz(testdir/'bundles/M111/transforms.npz')
src=reg(testdir/'candidate_input.py');spec=importlib.util.spec_from_file_location('frozen_view_math',src);view=importlib.util.module_from_spec(spec);spec.loader.exec_module(view)
testep=npz(testdir/'results/M111_action_endpoints.npz')
testx=view.normalize(view.raw_view(testep['anchor_logits'],testep['candidate_logits'],testep['anchor_route'],testep['candidate_route']),scaling['selector_mean'],scaling['selector_scale'])
views={'fit_current488':prep['R1_R2_candidate_conditioned'][fit],'internal_current122':prep['R1_R2_candidate_conditioned'][inside],
       'actual_R2_training109':trained['R2_inputs'],'Test_current79':testx}
reference=views['actual_R2_training109'];lo=reference.min(0);hi=reference.max(0);xrows=[]
for name,x in views.items():
    outside=(x<lo)|(x>hi)
    for j in range(8):xrows.append(dict(subset=name,coordinate=j,n=len(x),mean=float(x[:,j].mean()),std=float(x[:,j].std()),min=float(x[:,j].min()),max=float(x[:,j].max()),
        outside_training109_range_count=int(outside[:,j].sum()),records_outside_any_training_range=int(outside.any(1).sum()),not_an_OOD_classifier=True))
wc('frozen_selector_input_descriptive_coverage.csv',xrows)
trainlabels={str(rid):int(label) for rid,label in zip(on['ids'],on['labels'])};preference=[]
for act in sorted(set(trained['R2_action_names'].tolist())):
    for k,cn in enumerate(CN):
        mask=(trained['R2_action_names']==act)&np.array([trainlabels[str(v)]==k for v in trained['R2_record_ids']])
        preference.append(dict(action=act,class_name=cn,preference_rows=int(mask.sum()),distinct_records=len(set(trained['R2_record_ids'][mask].tolist())),helpful_rows=int((trained['R2_gains'][mask]>0).sum()),harmful_rows=int((trained['R2_gains'][mask]<0).sum())))
wc('actual_R2_supervision_by_class_action.csv',preference)

findings={
 'M2_Test_single_mean_median':[allm['Test79',s]['correct'] for s in ['MSRA_single','MSRA_mean','M2_median']],
 'M3_internal_base_anchor_RAW_final':[allm['internal122',s]['correct'] for s in ['M2_median','M3_anchor','M3_RAW','M3_final']],
 'M3_Test_base_anchor_RAW_final':[allm['Test79',s]['correct'] for s in ['M2_median','M3_anchor','M3_RAW','M3_final']],
 'Test_final_vs_anchor_changed_predictions':int((dt['stages']['M3_final'].argmax(1)!=dt['stages']['M3_anchor'].argmax(1)).sum()),
 'internal_dry_F1_contribution_of_M3_gain_pp':25*(allm['internal122','M3_final']['F1'][1]-allm['internal122','M2_median']['F1'][1]),
 'selector_test_AUC_n2_cannot_establish_reliable_ranking':True,
 'all_splits_frozen_existing_arrays_only':True,'new_model_forward_calls':0,'parameter_updates':0,'threshold_searches':0,
 'patient_independence':'UNKNOWN','Test_posthoc_diagnostic_not_new_confirmatory_validation':True}
wj('findings.json',findings)
wc('input_SHA256.csv',[dict(path=p,SHA256_before=h,SHA256_after=sha(p),unchanged=sha(p)==h) for p,h in READS.items()])
assert all(sha(p)==h for p,h in READS.items())
wj('execution_log.json',dict(command='D:/python/python.exe '+str(H/'diagnose_saved_outputs.py'),source_files=list(READS),elapsed_seconds=time.perf_counter()-START,
    no_model_import_or_forward=True,no_backward=True,no_optimizer=True,no_weight_or_threshold_fitting=True,
    diagnosis_scope='Saved snapshots only, cannot causally reconstruct historical training; no claim of clinical lesion/identity inference',
    not_available=['M3 output on original dev79 not found in fixed current source set; not generated','Reliable patient mapping','New independently untouched final set']))
print(json.dumps(findings,indent=2))
