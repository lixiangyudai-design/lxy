from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent;R=P.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
r=js(P/'execution_receipt.json');n=js(P/'independent_review_receipt.json')
assert r['state']=='COMPLETE_FIXED_RAY_BOUNDARY_AUDIT' and n['state']=='PASS_INDEPENDENT_RATIO_HALF_LINE_CHECK'
inputs=dict(r['source_SHA256']);inputs.update(n['source_SHA256'])
# Pin the saved H and direction data to the prior independent certificate, not only current file names.
prior_path=R/'route_correction_protection_direction_feasibility_20261114/independent_review_receipt.json'
prior=js(prior_path)
for path,h in prior['source_SHA256'].items():assert sha(Path(path))==h;inputs[path]=h
assert all(sha(Path(k))==v for k,v in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_FIXED_DIRECTION_SAFE_INTERVAL_AUDIT',decision='POSITIVE_TRAIN_CACHE_ALGEBRAIC_FEASIBILITY_ONLY_NO_AUTOMATIC_TRAINING',source_review=dict(status='PASS',fit488_alignment=True,cached_baseline_argmax_matches_rational=True,saved_H_and_vectors_match_prior_certificate=True,all_inputs_unchanged=True),logic_review=dict(status='PASS',normalized_weight_and_positive_ratio_independent_agreement=True,finite_endpoint_tie_rules_checked=True,no_step_grid_or_best_step=True,overlap_count_not_generally_simultaneous_correct_count=True,primary_two_intervals_have_positive_common_intersection=True),unproven_review=dict(status='LIMITS_EXPLICIT',finite_precision_production_readout='NOT_RUN',multi_step_training='NOT_RUN',held_out_evaluation='NOT_RUN',PCV_safe_correction='NOT_OBSERVED_IN_FIXED_RAYS',patient_independence='UNKNOWN',innovation_effectiveness='NOT_VERIFIED'),restrictions=dict(model_forward=0,backward=0,parameter_updates=0,optimizer_instances=0,DEV79=False,Test=False,internal122=False,step_selected=False,automatic_next_experiment=False),technical_failure=dict(original_independent_check_exit=1,reason='Infinity endpoint closure representation',finite_endpoint_tolerance_relaxed=False,fixed_version_exit=0))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='D:/python/python.exe '+str(P/'audit_safe_intervals.py'),exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='D:/python/python.exe '+str(P/'independent_ratio_boundary_check.py'),exit_code=1,reason='Unbounded endpoint closure comparison; failed script preserved'),dict(command='D:/python/python.exe '+str(P/'independent_ratio_boundary_check_v2.py'),exit_code=0,elapsed_seconds=n['elapsed_seconds'])],actual_scope='Read fit488 caches and fixed directions, rational class boundaries and Float64 logarithmic ray intervals only',source_SHA256=inputs,stop_reason='Predetermined fixed-ray analysis complete; no trained model or selected step',errors_preserved=['independent_review_attempt1_failure.json'])
with (P/'execution_log.json').open('x',encoding='utf-8') as f:json.dump(log,f,ensure_ascii=False,indent=2)
files={str(p):sha(p) for p in P.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for k,v in sorted(files.items()):f.write(v+'  '+k+'\n')
print(json.dumps(dict(state='COMPLETE',directory=str(P),inputs_unchanged=True,files_hashed=len(files)),ensure_ascii=False))
