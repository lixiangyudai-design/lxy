from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
p=js(P/'protocol.json');r=js(P/'execution_receipt.json');v=js(P/'independent_review_receipt_v2.json')
assert r['state']=='COMPLETE_SINGLE_GLOBAL_CONSTANT_AND_FAMILY_CONTROL' and v['state']=='PASS_INDEPENDENT_GLOBAL_CONSTANT_FAMILY_AND_METRICS'
inputs=dict(p['source_SHA256']);inputs.update(r['source_SHA256']);inputs.update(v['source_SHA256'])
assert all(sha(Path(k))==h for k,h in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_ONE_CONSTANT_CONTROL_AND_FAMILY_AUDIT',decision='LIMITED_SUPPORT_FOR_CASE_CONDITIONAL_CORRECTION_NOT_TOTAL_ACCURACY_SUPERIORITY',canonical_independent_receipt='independent_review_receipt_v2.json',attempt1_receipt_valid=False,source_review=dict(status='PASS',fixed_source_and_ID_alignment=True,all_historical_hashes_unchanged=True,constant_uses_fit_only=True),logic_review=dict(status='PASS',single_constant_not_grid=True,original_router_still_case_dependent=True,whole_safe_constant_family_checked=True,C_internal_case_outside_whole_constant_safe_family=True,constant_has_different_unique_correction=True,equal_total_correct_count=True,iterative_C_necessity_not_reinstated=True),unproven_review=dict(status='LIMITS_EXPLICIT',overall_superiority='NOT_ESTABLISHED',case_selectivity_stability='NOT_RUN',other_simple_case_dependent_heads='NOT_TESTED',third_method_novelty='NOT_VERIFIED',independent_generalization='NOT_VERIFIED'),execution=dict(route_kernel_calls=8,neural_forward=0,backward=0,training_updates=0,optimizer_instances=0,additional_constant_candidates=0,new_checkpoint=False,DEV79=False,Test=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_constant_control.py',exit_code=0),dict(command='evaluate_constant_control.py',exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='independent_constant_review.py',exit_code=1,reason='JSON serialization of unbounded endpoint; numeric assertions already passed'),dict(command='independent_constant_review_v2.py',exit_code=0,elapsed_seconds=v['elapsed_seconds'])],source_SHA256=inputs,errors_preserved=['independent_attempt1_serialization_failure.json'],stop_reason='Requested fixed control complete; no inference-rule construction from internal cases')
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(x):sha(x) for x in P.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,h in sorted(files.items()):q.write(h+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],decision=review['decision'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
