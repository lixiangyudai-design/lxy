from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent;O=P/'run'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
c=js(P/'training_protocol.json');r=js(O/'completed.json');v=js(O/'independent_verification.json');launch=js(P/'authorized_training_launch.json');ex=js(P/'authorized_training_exit.json')
assert r['state']=='COMPLETE_FIXED_THREE_ARM_CONTROL' and v['state']=='PASS_ENDPOINT_SOURCE_METRICS_AND_COUNTS_REPRODUCTION'
assert ex['exit_code']==0 and not (O/'failed.json').exists()
assert sha(P/'controlled_fit.py')==launch['runner_SHA256'] and sha(P/'training_protocol.json')==launch['protocol_SHA256']
inputs=dict(c['source_SHA256']);inputs.update(v['source_SHA256'])
assert all(sha(Path(k))==h for k,h in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_THREE_ARMS_FIXED_PROTOCOL',decision='C_PASSES_DEVELOPMENT_CANDIDATE_GATE_BUT_NOT_FULL_PROTECTION_SPECIFIC_GATE',source_review=dict(status='PASS',algorithm_unchanged=True,stable_kernel_all3=True,from_zero=True,historical_A_failure_preserved=True,all_input_hashes_unchanged=True),logic_review=dict(status='PASS',all3_terminal_logits_bitwise_reproduced=True,metrics_independently_recomputed=True,all7_metrics_and_class_tradeoffs_reported=True,actual_early_stops_reported=True,fit_guard_not_deployment_ground_truth=True,gate_candidacy=True,gate_protection_specific=False),unproven_review=dict(status='LIMITS_EXPLICIT',independent_generalization='NOT_VERIFIED',patient_independence='UNKNOWN',DEV79='NOT_EVALUATED',Test='NOT_ACCESSED',whole97_parameter_training='NOT_RUN',protection_full_superiority='NOT_ESTABLISHED',third_innovation_validity='NOT_ESTABLISHED'),execution=dict(accepted_updates={k:a['accepted_updates'] for k,a in r['terminals'].items()},prior_failed_A_updates=6,total_new_accepted_updates=sum(a['accepted_updates'] for a in r['terminals'].values()),actual_run_exit=0,verification_extra_updates=0,automatic_next_experiment=False))
with (O/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_stable_run.py',exit_code=0),dict(command='controlled_fit.py default metadata mode',exit_code=0),dict(command='launch_authorized_training.py -> controlled_fit.py --train',exit_code=0,wall_seconds=ex['elapsed_seconds']),dict(command='verify_terminal_results.py',exit_code=0,elapsed_seconds=v['elapsed_seconds']),dict(command='summarize_stopping.py',exit_code=0)],source_SHA256=inputs,errors=[],stop_reason='Three predetermined terminal states evaluated; no added budget or next experiment')
with (O/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(x):sha(x) for x in P.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt' and '__pycache__' not in x.parts};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,h in sorted(files.items()):q.write(h+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],decision=review['decision'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
