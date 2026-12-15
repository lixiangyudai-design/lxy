from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent;R=P.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
r=js(P/'execution_receipt.json');n=js(P/'independent_review_receipt.json');p=js(P/'protocol.json')
assert r['state']=='PASS_ISOLATED_STABLE_RATIO_KERNEL_AUDIT' and n['state']=='PASS_INDEPENDENT_SAVED_OUTPUT_CHECK'
inputs=dict(p['source_SHA256']);inputs.update(r['source_SHA256']);inputs.update(n['source_SHA256'])
assert all(sha(Path(k))==h for k,h in inputs.items())
assert r['state_before']==r['state_after'] and r['training_updates']==0
# Confirm historical run and implementation are still untouched and no B/C was started.
oldroot=R/'route_decision_protected_control_protocol_20261114'
launch=js(oldroot/'authorized_training_launch.json')
assert sha(oldroot/'controlled_fit.py')==launch['runner_SHA256']
assert sha(oldroot/'training_protocol.json')==launch['protocol_SHA256']
assert not (oldroot/'run/B_COMMON_DIRECTION').exists() and not (oldroot/'run/C_COMMON_DIRECTION_PROTECTED').exists()
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='PASS_ISOLATED_NUMERICAL_KERNEL_REVISION',source_review=dict(status='PASS',historical_training_and_checkpoint_unchanged=True,cache_ID_label_alignment=True,class_definition_byte_identical=True,only_new_kernel_body_changed=True),logic_review=dict(status='PASS',no_clipping_epsilon_or_hard_zero_branch=True,zero_initialization_exact=True,delta_gradient_connected=True,failure_candidate_repaired=True,previous_positive_candidate_and_six_step_classes_preserved=True,independent_saved_array_check=True),unproven_review=dict(status='LIMITS_EXPLICIT',B_and_C_training='NOT_RUN',new_kernel_full_training='NOT_RUN',GPU_CUDA_BF16='NOT_RUN',patient_independence='UNKNOWN',generalization='NOT_VERIFIED',classification_benefit_of_protection='NOT_VERIFIED'),execution=dict(training_updates=0,optimizer_instances=0,checkpoint_written=False,historical_replacement_installed=False,old_run_restarted=False,internal122=False,DEV79=False,Test=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_kernel_audit.py',exit_code=0),dict(command='verify_stable_kernel.py',exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='independent_saved_output_review.py',exit_code=0,elapsed_seconds=n['elapsed_seconds'])],source_SHA256=inputs,errors=[],stop_reason='Numerical kernel revision audited in isolation; do not resume old run or add training budget automatically')
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(x):sha(x) for x in P.iterdir() if x.is_file() and x.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,v in sorted(files.items()):q.write(v+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
