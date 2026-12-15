from pathlib import Path
import json,hashlib,ast,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((P/'training_protocol.json').read_text(encoding='utf-8'))
r=json.loads((P/'preflight_receipt.json').read_text(encoding='utf-8'))
assert r['state']=='PASS_PROTOCOL_AND_METADATA_ONLY' and not r['training_started']
assert r['protocol_SHA256']==sha(P/'training_protocol.json') and r['runner_SHA256']==sha(P/'controlled_fit.py')
for p,h in c['source_SHA256'].items():assert sha(Path(p))==h
for name in ['controlled_fit.py','route_residual.py','single_label_metrics.py']:ast.parse((P/name).read_text(encoding='utf-8'))
assert not (P/'run').exists()
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='PROTOCOL_AND_ENTRY_PREPARED_TRAINING_NOT_STARTED',source_review=dict(status='PASS',source_hashes_unchanged=True,fit_ID_label_group_alignment=True,split_disjoint_by_record=True,patient_independence='UNKNOWN'),logic_review=dict(status='STATIC_REVIEW_ONLY',three_arms_separate_direction_and_guard=True,same9_trainable_parameters_and_zero_initialization=True,original_correct_protection_count=449,no_candidate_t_warm_start=True,guard_uses_training_labels_only=True,internal122_terminal_only=True,optimizer_changed_explicit=True),unproven_review=dict(status='LIMITS_EXPLICIT',multi_step_gradient_LP_and_step_execution='NOT_RUN',learnability='NOT_RUN',internal_effectiveness='NOT_RUN',original_CUDA_BF16='NOT_RUN',independent_generalization='NOT_VERIFIED',all97_parameter_training='NOT_RUN'),execution=dict(default_metadata_preflight_passed=True,model_instantiated=False,forward=0,backward=0,training_updates=0,training_run_directory_exists=False,DEV79=False,Test=False,internal_metrics=False),preparation_errors_preserved=['preparation_attempt1_failure.json','preflight_attempt1_failure.json'],stop_reason='Fixed reviewable protocol and executable entry ready; no automatic training')
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='prepare_protocol.py attempt1',exit_code=1,scope='Parse failure, no body executed'),dict(command='prepare_protocol.py corrected',exit_code=0,scope='Protocol and source copies'),dict(command='controlled_fit.py metadata preflight attempt1',exit_code=1,scope='Path suffix failure before model import'),dict(command='controlled_fit.py corrected default mode',exit_code=0,scope='Metadata only')],training_commands_executed=[],source_SHA256=c['source_SHA256'],no_historical_outputs_overwritten=True)
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
items={str(p):sha(p) for p in P.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'};items.update(c['source_SHA256'])
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,v in sorted(items.items()):q.write(v+'  '+k+'\n')
print(json.dumps(dict(state=review['state'],files_hashed=len(items),directory=str(P)),ensure_ascii=False))
