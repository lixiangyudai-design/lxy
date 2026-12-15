from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
p=js(P/'protocol.json');r=js(P/'execution_receipt.json');v=js(P/'independent_review_receipt.json')
assert r['state']=='COMPLETE_C_INDEPENDENT_TRAIN_CALIBRATION_AND_FAMILY_AUDIT'
assert v['state']=='PASS_INDEPENDENT_RATIO_FAMILY_AND_METRIC_REVIEW'
assert all(v['C_vs_train_calibrated'][s]['all_predictions_same'] for s in ['fit488','internal122'])
inputs=dict(p['source_SHA256']);inputs.update(r['source_SHA256']);inputs.update(v['source_SHA256'])
assert all(sha(Path(k))==h for k,h in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_FALSIFIABLE_GUARD_EVIDENCE_AUDIT',decision='SAFE_ADAPTATION_PROBLEM_SUPPORTED_C_ITERATIVE_GUARD_NECESSITY_NOT_SUPPORTED_ON_CURRENT_RECORDS',source_review=dict(status='PASS',B_C_and_cache_provenance=True,historical_inputs_unchanged=True,fit_and_internal_alignment=True),logic_review=dict(status='PASS',kappa_uses_fit449_only=True,no_C_scale_dependency=True,no_internal_selection=True,one_actual_candidate=True,internal_family_diagnostics_retrospective_only=True,independent_ratio_bounds_and_metrics_verified=True,all610_C_classes_reproduced_by_simple_calibration=True),unproven_review=dict(status='LIMITS_EXPLICIT',iterative_C_unique_benefit='NOT_SUPPORTED_BY_CURRENT_COMPARISON',general_safe_adaptation_usefulness='SUPPORTED_EXPLORATORY',new_method_novelty='NOT_VERIFIED',repeated_seed_stability='NOT_RUN',patient_independence='UNKNOWN',independent_generalization='NOT_VERIFIED'),execution=dict(route_kernel_calls=8,neural_model_forward=0,backward=0,training_updates=0,optimizer_instances=0,extra_selected_scales=0,DEV79=False,Test=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_guard_evidence.py',exit_code=0),dict(command='audit_guard_evidence.py',exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='independent_guard_evidence_review.py',exit_code=0,elapsed_seconds=v['elapsed_seconds'])],source_SHA256=inputs,errors=[],stop_reason='Predetermined evidence audit complete; report counterevidence without searching for favorable configurations')
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(x):sha(x) for x in P.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,h in sorted(files.items()):q.write(h+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],decision=review['decision'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
