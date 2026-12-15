from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
r=js(P/'execution_receipt.json');n=js(P/'independent_review_receipt.json')
assert r['state']=='PASS_FIXED_CPU_FP32_FUNCTIONAL_READOUT' and n['state']=='PASS_INDEPENDENT_CACHED_READOUT_ARITHMETIC'
inputs=dict(r['source_SHA256']);inputs.update(n['source_SHA256'])
assert all(sha(Path(k))==v for k,v in inputs.items()) and r['state_before']==r['state_after']
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE_FIXED_PRECISION_READOUT_CHECK',decision='CPU_FP32_FUNCTIONAL_READOUT_PASS_ONLY_CONTROLLED_TRAINING_PROTOCOL_NOT_STARTED',source_review=dict(status='PASS',byte_identical_interface=True,fit488_ID_label_source_chain=True,all_inputs_unchanged=True),logic_review=dict(status='PASS',t_fixed_before_candidate_forward=True,no_alternate_t_tested=True,neutral_model_unchanged=True,temporary_functional_last_layer_explicit=True,all449_protected_and_exact2_corrected=True,one_correction_has_both_branch_argmax_wrong=True,independent_cached_arithmetic_pass=True),unproven_review=dict(status='LIMITS_EXPLICIT',original_CUDA_BF16_end_to_end='NOT_RUN',learnability='NOT_RUN',training='NOT_RUN',heldout_effectiveness='NOT_RUN',PCV_correction='NOT_OBSERVED',patient_independence='UNKNOWN',innovation_effectiveness='NOT_VERIFIED'),restrictions=dict(optimizer=0,backward=0,training_updates=0,historical_parameters_modified=False,original_EI_forward=0,isolated_head_forward=3,new_checkpoint_saved=False,DEV79=False,Test=False,internal122=False,automatic_next_experiment=False))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as q:json.dump(review,q,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='D:/python/python.exe '+str(P/'check_fixed_readout.py'),exit_code=0,elapsed_seconds=r['elapsed_seconds']),dict(command='D:/python/python.exe '+str(P/'independent_cached_readout_review.py'),exit_code=0,elapsed_seconds=n['elapsed_seconds'])],source_SHA256=inputs,errors=[],stop_reason='One pre-fixed candidate and independent review complete; no training authorized by this stage')
with (P/'execution_log.json').open('x',encoding='utf-8') as q:json.dump(log,q,ensure_ascii=False,indent=2)
files={str(p):sha(p) for p in P.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as q:
    for k,v in sorted(files.items()):q.write(v+'  '+k+'\n')
print(json.dumps(dict(state='COMPLETE',directory=str(P),files_hashed=len(files)),ensure_ascii=False))
