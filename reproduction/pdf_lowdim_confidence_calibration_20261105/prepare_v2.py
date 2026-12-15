"""Metadata lookup repair only; original failed preparation preserved."""
from pathlib import Path
from datetime import datetime
import hashlib,json
H=Path(__file__).resolve().parent;OLD=H.parent/'pdf_reliability_initialization_precheck_20261105'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
old=read(OLD/'protocol.json');done=read(OLD/'completed.json');verification=read(OLD/'independent_verification.json');assert verification['status']=='PASS' and done['state']=='completed'
expected={str(Path(p).resolve()):s for s,p in [line.split('  ',1) for line in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()]}
# Resolve metadata through the old input manifest only after verifying that manifest.
oldinputs=OLD/'input_manifest.json';assert sha(oldinputs)==expected[str(oldinputs.resolve())]
for path,s in read(oldinputs).items():
 path=str(Path(path).resolve())
 if path in expected:assert expected[path]==s
 expected[path]=s
paths={k:old['paths'][k] for k in ['train_baseline','val_baseline','feature_provenance']}
paths.update(previous_protocol=str(OLD/'protocol.json'),previous_completed=str(OLD/'completed.json'),previous_predictions=str(OLD/'reliability_predictions.npz'),previous_verification=str(OLD/'independent_verification.json'),previous_split=str(OLD/'split_locked.json'),previous_input_manifest=str(oldinputs))
manifest={p:expected[str(Path(p).resolve())] for p in paths.values()}
assert all(sha(p)==s for p,s in manifest.items())
split=read(OLD/'split_locked.json');save('split_locked.json',split)
protocol=dict(created=datetime.now().astimezone().isoformat(),paths=paths,class_order=old['class_order'],device='CPU',seed=0,parameters=8,features='Per frozen branch: maximum Softmax probability, probability top1-top2 gap, entropy/log4; no CLS, label or raw image input',predictor='two Linear(3,1) log-odds corrections, zero weights/biases; TCP_hat=sigmoid(logit(pmax)+delta) in exact-identity difference form',initial_prior='maximum Softmax, not previous constant .5',initial_route='a_m=TCP_hat_m/pmax_m, old Bx2 route modulated by a; delta0 gives a=1 exactly',target='same TRAIN true-class probability of frozen CFP/robust OCT branch',loss='same mean squared error over two TCPs',optimizer=old['optimizer'],updates=200,batch='same full fitting subset488',checkpoint='endpoint200 only, no early stop or best point',split='Same488/122 record-level split as previous probe; now reused for development; upstream saw all610, not OOF or independent',developer79='initialization identity only, never trained-head evaluation',criteria=dict(identity='all610 TRAIN and79 DEV native logits and probabilities bitwise unchanged; gradients finite nonzero',target_increment='both internal-heldout branch MSE strictly lower than maximum-Softmax MSE',relative_increment='internal-heldout exactly-one-correct selection strictly above maximum Softmax18/24, previous estimator15/24 and always-OCT13/24'),changes_vs_previous=['CLS input replaced by3 confidence statistics per branch','capacity1538 to8','prediction starts frompmax rather than.5','route uses calibration ratio rather than raw predictedTCP; zero identity remains'],limits=['Not a single-factor input/capacity ablation','No label or validation-based feature or parameter search','Same internal holdout has influenced this design; developer result only','Dry19 training source contains no branch errors','No patient independence mapping','Original PDF confidence supervision only borrowed; not full Co-Belief/RC','Initialization identity does not guarantee postfit classification protection'],no_gpu=True,no_test=True,no_original_model_forward=True,no_79_endpoint=True,no_search=True,real_fit_runs=1,stop='Stop after one CPU calibration probe; no formal fusion training or next model')
save('protocol.json',protocol);save('input_manifest.json',manifest)
save('pre_execution_serial_review.json',dict(source='PASS old export/prediction/protocol hashes independently verified; metadata resolved through verified old input manifest',logic='PASS calibration learns an increment over pmax; same target/budget/split; multiple changes explicitly disclosed',unsupported_claims='PASS no original-PDF efficacy, causal high-dimensional-overfit, independent generalization or guaranteed preservation claim',preparation_failure='Attempt1 metadata lookup KeyError, no model update; prepare.py and failure receipt preserved; v2 only repairs source lookup',decision='ONE_CPU_PROBE_ONLY'))
save('payload_SHA256.json',{n:sha(H/n) for n in ['calibration.py','prepare.py','prepare_v2.py','preparation_attempt1_failure.json','run.py','protocol.json','input_manifest.json','split_locked.json','pre_execution_serial_review.json']})
print(json.dumps(dict(state='LOCKED',fit=488,holdout=122,parameters=8,updates=200,trained_head_dev79_evaluation=False)))
