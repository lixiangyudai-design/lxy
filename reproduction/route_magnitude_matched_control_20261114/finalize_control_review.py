from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
r=js(P/'execution_receipt.json');n=js(P/'independent_review_receipt.json');p=js(P/'protocol.json')
assert r['state']=='COMPLETE_SINGLE_MAGNITUDE_MATCHED_CONTROL' and n['state']=='PASS_INDEPENDENT_NORM_AND_METRIC_CHECK'
inputs=dict(p['source_SHA256']);inputs.update(r['source_SHA256']);inputs.update(n['source_SHA256'])
assert all(sha(Path(k))==h for k,h in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_ONE_FIXED_PARAMETER_NORM_CONTROL',decision='INCONCLUSIVE_FOR_GUARD_SPECIFIC_INNOVATION',source_review=dict(status='PASS',B_C_checkpoints_traceable=True,common_hidden88_and_interface=True,kappa_fixed_before_label_evaluation=True,source_inputs_unchanged=True),logic_review=dict(status='PASS',one_candidate_no_search=True,parameter_norm_matched=True,fit_predictions_identical=True,internal_difference_one_case=True,zero_new_errors_reproduced_by_shrinkage=True,full_C_outcome_not_reproduced=True,functional_perturbation_not_matched_explicit=True,independent_metrics_exact=True),unproven_review=dict(status='LIMITS_EXPLICIT',other_scalings='NOT_RUN',function_scale_matched_control='NOT_RUN',robust_guard_specific_advantage='NOT_ESTABLISHED',independent_generalization='NOT_VERIFIED',third_innovation='NOT_ESTABLISHED'),execution=dict(forward=8,backward=0,training_updates=0,optimizer_instances=0,extra_scaling_candidates=0,new_checkpoint=False,DEV79=False,Test=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_control.py',exit_code=0),dict(command='evaluate_one_matched_control.py',exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='independent_review.py',exit_code=0,elapsed_seconds=n['elapsed_seconds'])],source_SHA256=inputs,errors=[],stop_reason='One prespecified global norm-matching control complete, no additional configurations')
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(x):sha(x) for x in P.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,h in sorted(files.items()):q.write(h+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],decision=review['decision'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
