from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
p=js(P/'protocol.json');r=js(P/'execution_receipt.json');v=js(P/'independent_review_receipt.json')
assert r['state']=='COMPLETE_SINGLE_FIT_DELTA_RMS_MATCHED_CONTROL' and v['state']=='PASS_INDEPENDENT_FIT_RMS_AND_METRICS'
inputs=dict(p['source_SHA256']);inputs.update(r['source_SHA256']);inputs.update(v['source_SHA256'])
assert all(sha(Path(k))==h for k,h in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_ONE_FIXED_FIT_DELTA_RMS_CONTROL',decision='PRIOR_UNIQUE_INTERNAL_CORRECTION_REPRODUCED_NO_GUARD_SPECIFIC_EVALUATION_BENEFIT_ESTABLISHED',source_review=dict(status='PASS',B_C_terminal_sources=True,fit_delta_reference_verified=True,kappa_uses_fit_delta_only=True,all_input_hashes_unchanged=True),logic_review=dict(status='PASS',one_candidate_no_grid=True,actual_fit_RMS_matched=True,internal_all122_classes_identical_to_C=True,internal_rank_metrics_not_worse=True,fit_guard_not_fully_reproduced=True,reference_scale_depends_on_C_explicit=True,full_pipeline_substitution_not_claimed=True,independent_metrics_exact=True),unproven_review=dict(status='LIMITS_EXPLICIT',all_global_shrinkage_alternatives='NOT_TESTED',independent_self_sufficient_simpler_training='NOT_ESTABLISHED',guard_specific_robust_advantage='NOT_ESTABLISHED',patient_independence='UNKNOWN',independent_generalization='NOT_VERIFIED',third_innovation='NOT_ESTABLISHED'),execution=dict(forward=8,backward=0,training_updates=0,optimizer_instances=0,new_checkpoint=False,additional_scales=0,DEV79=False,Test=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_delta_control.py',exit_code=0),dict(command='evaluate_delta_control.py',exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='independent_delta_review.py',exit_code=0,elapsed_seconds=v['elapsed_seconds'])],source_SHA256=inputs,errors=[],stop_reason='One requested fit-RMS control complete; no next experiments')
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(x):sha(x) for x in P.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,h in sorted(files.items()):q.write(h+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
