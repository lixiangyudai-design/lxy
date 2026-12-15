from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((P/'execution_receipt.json').read_text(encoding='utf-8'))
n=json.loads((P/'independent_review_receipt.json').read_text(encoding='utf-8'))
assert r['state']=='COMPLETE_TANGENT_FEASIBILITY_ONLY'
assert n['state']=='PASS_INDEPENDENT_VECTOR_CERTIFICATE_CHECK'
inputs=dict(r['source_SHA256']);inputs.update(n['source_SHA256'])
assert all(sha(Path(k))==v for k,v in inputs.items())
stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
review=dict(completed_at=stamp,state='COMPLETE',decision='NO_GO_STRICT_NONDECREASING_MARGIN_TRAINING_AT_CURRENT_INITIALIZATION',source_review=dict(status='PASS',fit488_ID_label_alignment=True,initialization_hash_match=True,prior_inputs_unchanged=True,analytic_FP64_reconstruction_close_to_saved_CPU_FP32=True,CUDA_BF16_end_to_end='NOT_RUN'),logic_review=dict(status='PASS',six_predefined_cases_all_reported=True,independent_KKT_and_rank_review=True,negative_cosine_does_not_prove_no_common_descent=True,margin_decrease_not_prediction_flip=True,all_margin_structural_zero_proof=True,nearest_margin_full_zero_cone='NOT_PROVEN'),unproven_review=dict(status='LIMITS_EXPLICIT',finite_safe_step='NOT_RUN',actual_corrections='NOT_EVALUATED',hidden_layer_later_geometry='NOT_RUN',patient_independence='UNKNOWN',independent_generalization='NOT_VERIFIED',innovation_validity='NOT_VERIFIED'),restrictions=dict(model_forward=0,backward=0,optimizer=0,parameter_updates=0,DEV79=False,Test=False,internal122=False,automatic_next_experiment=False),runtime_seconds=dict(analysis=r['elapsed_seconds'],independent_review=n['elapsed_seconds']))
with (P/'completion_and_serial_review.json').open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
log=dict(completed_at=stamp,commands=[dict(command='D:/python/python.exe '+str(P/'analyze_direction_feasibility.py'),exit_code=0),dict(command='D:/python/python.exe '+str(P/'independent_certificate_review.py'),exit_code=0)],source_files=inputs,actual_scope='Fixed fit488 initial tangent vectors; six LPs and one independent no-solver certificate review',errors=[],stop_reason='Completed predetermined vector analysis; do not automatically relax constraints or train')
with (P/'execution_log.json').open('x',encoding='utf-8') as f:json.dump(log,f,ensure_ascii=False,indent=2)
files={str(p):sha(p) for p in P.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'};files.update(inputs)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for k,v in sorted(files.items()):f.write(v+'  '+k+'\n')
print(json.dumps(dict(state='COMPLETE',directory=str(P),files_hashed=len(files)),ensure_ascii=False))
