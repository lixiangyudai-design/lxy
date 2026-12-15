"""Saved-array arithmetic and bounded source review; never imports model code."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, math, time
from datetime import datetime, timezone
import numpy as np

O=Path(__file__).resolve().parent
B=O.parent
T=time.perf_counter()
READS={}
C=['no_amd','dry_amd','pcv','wet_amd']
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reg(rel):
    p=B/rel
    if p not in READS:READS[p]=h(p)
    return p
def rj(rel):return json.loads(reg(rel).read_text(encoding='utf-8-sig'))
def rc(rel):
    with reg(rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(name,x):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(name,rs):
    assert rs
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

wj('scope.json',dict(task='L2D continuation: existing supervision sources and old objective coverage',
    plan='No training; compare saved endpoint CE preference with action benefit; trace actual old objective/constraints',
    primary_action0='PROTECTED_ANCHOR',primary_action1='SCORES_PLUS_CLS_RAW',
    no_new_rule=True,no_new_loss_executed=True,no_threshold_search=True,
    created_utc=datetime.now(timezone.utc).isoformat()))

old='route_l2d_action_loss_data_audit_20261115/'
rows=rc(old+'action_supervision_per_record.csv')
manifest=rc(old+'source_manifest.csv')
assert len(rows)==610 and len({r['record_id'] for r in rows})==610
expected={r['path']:r['SHA256_before'] for r in manifest}
protocol=rj('route_score_cls_matched_screen_20261115/protocol.json')
completed=rj('route_score_cls_matched_screen_20261115/run/completed.json')
runp=reg('route_score_cls_matched_screen_20261115/run_fixed.py')
runtext=runp.read_text(encoding='utf-8-sig')
assert h(runp)==protocol['scripts_SHA256']['run_fixed.py']
receipt=rj(old+'review_receipt.json')
assert receipt['state']=='PASS_SAVED_ACTION_LOSS_DATA_AUDIT'
historical_actions=rc('route_conditioned_correction_feasibility_20261114/verified_outputs/fit488_action_and_sensitivity.csv')
assert h(reg('route_conditioned_correction_feasibility_20261114/verified_outputs/fit488_action_and_sensitivity.csv'))==protocol['source_SHA256'][str(B/'route_conditioned_correction_feasibility_20261114/verified_outputs/fit488_action_and_sensitivity.csv')]
oldactions={r['record_id']:r for r in historical_actions}
assert len(oldactions)==488
values={}
for subset in ['fit488','internal122']:
    p=reg(f'route_score_cls_matched_screen_20261115/run/{subset}_predictions.npz')
    assert h(p)==expected[str(p)]
    with np.load(p,allow_pickle=False) as z:
        values[subset]={k:z[k].copy() for k in ['record_ids','labels','PROTECTED_ANCHOR_logits','SCORES_PLUS_CLS_RAW_logits']}
    rr=[r for r in rows if r['subset']==subset]
    assert [r['record_id'] for r in rr]==values[subset]['record_ids'].tolist()
    assert [int(r['true_label']) for r in rr]==values[subset]['labels'].tolist()

details=[]
stats=defaultdict(list)
coverage=Counter()
def ce(z,y):
    m=max(z)
    return m+math.log(math.fsum(math.exp(v-m) for v in z))-z[y]
for subset,v in values.items():
    for i,rid in enumerate(v['record_ids']):
        y=int(v['labels'][i]); a=v['PROTECTED_ANCHOR_logits'][i].astype(float).tolist();b=v['SCORES_PLUS_CLS_RAW_logits'][i].astype(float).tolist()
        b0=int(max(range(4),key=a.__getitem__)==y);b1=int(max(range(4),key=b.__getitem__)==y)
        gain=b1-b0; l0=ce(a,y);l1=ce(b,y); benefit=l0-l1
        p='ADOPT' if benefit>0 else 'KEEP' if benefit<0 else 'TIE'
        label=oldactions[str(rid)]['action_label'] if subset=='fit488' else 'NOT_A_FITTING_RECORD'
        used=label in ['INCREASE_CFP','INCREASE_OCT']
        aligned=None if gain==0 else (benefit*gain>0)
        if gain:assert aligned
        stats[subset,gain].append(benefit)
        coverage[subset,label,gain]+=1
        details.append(dict(subset=subset,record_id=str(rid),true_class=C[y],
            action0_correct=b0,action1_correct=b1,action_gain=gain,
            CE_action0=l0,CE_action1=l1,CE_benefit_of_adopting=benefit,
            CE_prefers=p,CE_agrees_with_unique_correct_action='NOT_APPLICABLE' if aligned is None else aligned,
            historical_action_label=label,used_in_old28_CE_objective=used,
            interpretation='Endpoint comparison only; not a training gradient or historical causal contribution'))

aggregate=[]
for (subset,gain),v in sorted(stats.items()):
    aggregate.append(dict(subset=subset,action_gain=gain,n=len(v),
        CE_prefers_adopt=sum(x>0 for x in v),CE_prefers_keep=sum(x<0 for x in v),CE_ties=sum(x==0 for x in v),
        CE_benefit_sum=math.fsum(v),CE_benefit_mean=math.fsum(v)/len(v),minimum=min(v),maximum=max(v)))
coverrows=[dict(subset=s,historical_action_label=l,action_gain=g,n=n) for (s,l,g),n in sorted(coverage.items())]
assert sum(r['used_in_old28_CE_objective'] for r in details)==28
assert sum(r['used_in_old28_CE_objective'] and r['action_gain']==1 for r in details)==12
assert sum(r['used_in_old28_CE_objective'] and r['action_gain']==0 for r in details)==16
assert all(r['historical_action_label']=='KEEP_OR_SAFE_INTERVAL' for r in details if r['subset']=='fit488' and r['action_gain']==-1)

# Bounded known inventories only; no resource contents or raw image directories opened.
resources=rc('ei_robust_readout_validation_resource_audit_20261105/evaluation_resource_inventory.csv')
older=rc('demo_classwise_fusion_feasibility_audit_20261023/prediction_cache_eligibility.csv')
rj('route_score_cls_matched_preparation_20261115/prepared/cache_and_initialization_receipt.json')
rj('route_score_cls_matched_preparation_20261115/independent_preparation_review.json')
eligible=[
    dict(resource='Current fixed actions on fit488',source='current arrays, protocol, prior identity receipt',
         usable_for='exploratory engineering fitting only',independent_action_supervision=False,
         reason='upstream trained on610; proposed correction fitted within488;26 action preferences',
         local_verification='IDs, labels, source hashes and endpoint arithmetic verified this turn'),
    dict(resource='Current fixed actions on internal122',source='current arrays and protocol',
         usable_for='reused internal development endpoint; not fitting',independent_action_supervision=False,
         reason='not used by this small head, but upstream trained on610 and internal reused;12 preferences',
         local_verification='IDs, labels, hashes and endpoint arithmetic verified this turn'),
    dict(resource='79 MMC-AMD validation records',source='existing resource inventory only',
         usable_for='repeated development, not new calibration',independent_action_supervision=False,
         reason='already repeatedly used; no arrays opened this turn',local_verification='historical inventory read only'),
    dict(resource='Historical DeMo/EI candidate OOF inventories',source='old prediction_cache_eligibility.csv',
         usable_for='historical provenance context only',independent_action_supervision=False,
         reason='old model versions, no full-chain exclusions; cannot replace current two actions',local_verification='inventory read only, no old predictions loaded'),
    dict(resource='TOPCON-MM',source='existing resource inventory only',
         usable_for='NOT_VERIFIED for present frozen four-class task',independent_action_supervision=False,
         reason='inventory describes different11class task and lacks verified PCV mapping/use history; no new metadata/data read',local_verification='historical inventory read only; current existence not refreshed'),
    dict(resource='Trusted patient mapping / new independent calibration pool',source='known inventories and current source manifests',
         usable_for='NOT_AVAILABLE in bounded evidence',independent_action_supervision=False,
         reason='no current paired action predictions with complete exclusion provenance identified',local_verification='bounded sources only; not an exhaustive absence claim')]
assert any('TOPCON-MM' in r['resource'] for r in resources)
assert any('not held out' in r.get('training_exposure','') for r in older)

wc('per_record_objective_action_comparison.csv',details)
wc('CE_vs_action_summary.csv',aggregate)
wc('historical_objective_coverage.csv',coverrows)
wc('supervision_resource_eligibility.csv',eligible)
wj('source_protocol_discrepancy.json',dict(
    actual_run_SHA256=h(runp),run_matches_original_protocol_hash=True,
    protocol_finite_acceptance=protocol['training_rule']['finite_acceptance'],
    actual_source={
        'objective':'run_fixed.py:35-37,48 mean CE on historical28 selected records',
        'LP':'run_fixed.py:52-57 constraints built from those28 per-record gradients and2 group means only',
        'backtracking':'run_fixed.py:60-64 Armijo on the28 mean CE only; no old-correct prediction check here',
        'postfit_protection':'run_fixed.py:70-76 safe_scale protects451 anchor-correct fit predictions after terminal',
        'no_449_or_451_per_step_check':True},
    finding='Protocol sentence mentioning extra C/all449 finite-step protection is not implemented in this actual two-arm loop',
    retained_facts='Saved endpoint metrics/counts and final SAFE protection unchanged; discrepancy concerns training-stage interpretation',
    cannot_conclude='NO_COMMON_DESCENT does not prove that corrections and protection have no joint direction: these old-correct records were not LP constraints',
    historical_files_edited=False))

# Second arithmetic path uses exported probabilities/logits and numpy logaddexp reduction.
assert len(details)==610
for d in details:
    source=next(r for r in rows if r['subset']==d['subset'] and r['record_id']==d['record_id'])
    y=C.index(d['true_class'])
    zs=[np.array([float(source[tag+'_logit_'+c]) for c in C]) for tag in ['action0','action1']]
    other=[float(np.logaddexp.reduce(z)-z[y]) for z in zs]
    assert max(abs(other[0]-d['CE_action0']),abs(other[1]-d['CE_action1']))<4e-15
    assert int(source['action_gain'])==d['action_gain']
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=before,SHA256_after=h(p),unchanged=h(p)==before) for p,before in READS.items()])
assert all(h(p)==before for p,before in READS.items())
wj('execution_log.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),
    read_files=[str(p) for p in READS],elapsed_seconds=time.perf_counter()-T,
    executed_command='D:/python/python.exe <new directory>/audit_objective_coverage.py',
    manual_preinspection='Known directory one-level listings and bounded report text search; no whole-project or image scan',
    source_code_only_read=True, model_forward=0,autograd=0,optimizer_instances=0,updates=0,GPU_jobs=0,
    DEV79_arrays=False,Test_content=False,
    Test_metadata_note='Prior non-Test audit inventory has a historical Test qualification row; no Test paths opened',
    independent_new_source='NOT_IDENTIFIED_WITHIN_BOUND_SCOPE',
    stop='Arithmetic and actual code coverage audit complete; no selector or training task created'))
wj('review_receipt.json',dict(state='PASS_SAVED_ARITHMETIC_AND_CODE_TRACE',
    independent_formula_max_tolerance=4e-15,unique_action_cases=38,CE_preference_disagreements_on_these_cases=0,
    fit26_internal12=True,old_objective28_equals12helpful_plus16ties=True,
    all14harmful_in_historical_KEEP=True,actual_run_hash_matches=True,
    final_SAFE_protection_is_not_stepwise_protection=True,
    source_inventory_not_exhaustive=True,source_files_unchanged=True,
    interpretation='Endpoint arithmetic and source scope, not causal training attribution or proof of L2D efficacy'))
print(json.dumps({'CE_action':aggregate,'coverage':coverrows,'source_discrepancy':True,'trained':False},ensure_ascii=True,indent=2))
