from pathlib import Path
import hashlib,json,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((P/'objective_gradient_receipt.json').read_text(encoding='utf-8'))
n=json.loads((P/'independent_arithmetic_receipt.json').read_text(encoding='utf-8'))
assert r['state']=='COMPONENTS_DEFINED_ZERO_UPDATE_COMPLETE'
assert n['state']=='PASS_INDEPENDENT_NUMPY_ARITHMETIC'
sources=dict(r['source_SHA256']);sources.update(n['source_SHA256'])
assert all(sha(Path(k))==v for k,v in sources.items())
assert sha(P/'route_residual.py')==sha(P.parent/'route_conditioned_residual_interface_20261114/route_residual.py')
assert r['state_before']==r['state_after'] and r['parameter_updates']==0
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_ZERO_UPDATE_ONLY',decision='NO_GO_DIRECT_TRAINING_WITH_CURRENT_COMPONENTS',source_review=dict(status='PASS',input_hashes_unchanged=True,interface_source_byte_identical=True,fit488_alignment_verified=True,native_BF16_input_scores=True,current_gradient_execution='CPU_FP32_head_with_cached_native_scores; not end-to-end CUDA BF16'),logic_review=dict(status='PASS',protection_zero_gradient_expected=True,zero_gradient_cosine='UNDEFINED',margin_decrease_is_not_misclassification=True,subgroup_gradient_reductions_verified=True,all_488_records_and_1464_margin_pairs_disclosed=True),unproven_review=dict(status='LIMITS_EXPLICIT',finite_update_safety='NOT_RUN',trained_hidden_geometry='NOT_RUN',constraint_projection='NOT_RUN',correction_and_protection_simultaneously_feasible='UNKNOWN',patient_independence='UNKNOWN',generalization='NOT_VERIFIED'),restrictions=dict(parameter_updates=0,optimizer_instances=0,EI_encoder_forward=False,internal122_selection=False,DEV79=False,Test=False,lambda_selected=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='D:/python/python.exe '+str(P/'check_objective_gradients.py'),state='COMPLETED_RECEIPT_VERIFIED',exit_code='NOT_CAPTURED_IN_CURRENT_CONTEXT',elapsed_seconds=r['elapsed_seconds']),dict(command='D:/python/python.exe '+str(P/'independent_arithmetic_review.py'),state='COMPLETED',exit_code=0,elapsed_seconds=n['elapsed_seconds']),dict(command='D:/python/python.exe '+str(P/'finalize_audit.py'),state='RUNNING_FINALIZATION_AT_WRITE')],read_files=list(sources),inputs_rechecked_unchanged=True,execution_scope='CPU cached fit488 gradients; independent NumPy arithmetic; no parameter changes',stop_reason='Current zero-initialized protection has no initial restoring gradient; do not automatically train',errors=[])
with (P/'execution_log.json').open('x',encoding='utf-8') as f:json.dump(log,f,ensure_ascii=False,indent=2)
files={str(p):sha(p) for p in P.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'}
files.update(sources)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for name,h in sorted(files.items()):f.write(h+'  '+name+'\n')
print(json.dumps(dict(state=review['state'],decision=review['decision'],files_hashed=len(files),directory=str(P)),ensure_ascii=False))
