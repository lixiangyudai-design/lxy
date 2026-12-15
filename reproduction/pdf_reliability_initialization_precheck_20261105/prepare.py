from pathlib import Path
import hashlib,json
from datetime import datetime
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
H=Path(__file__).resolve().parent;R=H.parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
old=json.loads((R/'reproduction/proker_fixed_offline_screen_20261105/protocol.json').read_text(encoding='utf-8'))
inputs=json.loads((R/'reproduction/proker_fixed_offline_screen_20261105/input_manifest.json').read_text(encoding='utf-8'))
paths={k:old['paths'][k] for k in ['train_features','val_features','train_baseline','val_baseline','feature_provenance']}
manifest={p:inputs[p] for p in paths.values()}
extra=[R/'nets/ei_fusion.py',R/'nets/processor.py',R/'reproduction/proker_zero_optimizer_interface_20261105/median_readout.py',R/'reproduction/third_module_reliability_candidate_review_20261105/author_sources/Yinan-Xia__PDF__src__models__latefusion_pdf.py.txt',R/'reproduction/third_module_reliability_candidate_review_20261105/author_sources/Yinan-Xia__PDF__train_pdf.py.txt']
for p in extra:manifest[str(p)]=sha(p)
assert all(sha(p)==h for p,h in manifest.items())
with np.load(paths['train_baseline'],allow_pickle=False) as f:ids=f['ids'].copy();labels=f['labels'].copy()
assert len(ids)==610 and len(set(ids))==610
fit,hold=next(StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=0).split(np.zeros(610),labels))
split=dict(seed=0,fit_indices=fit.tolist(),holdout_indices=hold.tolist(),fit_ids=ids[fit].tolist(),holdout_ids=ids[hold].tolist(),fit_class_counts=np.bincount(labels[fit],minlength=4).tolist(),holdout_class_counts=np.bincount(labels[hold],minlength=4).tolist(),scope='Reliability-head internal record holdout; upstream EI/MSRA saw these records, not whole-pipeline OOF, not patient-independent')
save('split_locked.json',split)
protocol=dict(created=datetime.now().astimezone().isoformat(),paths=paths,class_order=old['class_order'],seed=0,device='CPU',precision='FP32',predictor='two independent Linear(768,1)+Sigmoid; zero weight/bias initialization',parameters=1538,feature_scaling='None, original raw cached CLS; OCT mean CLS predicts robust OCT branch TCP',targets='Softmax frozen CFP/robust OCT logits at TRAIN true class only',loss='mean squared error averaged over two branch TCPs; follows PDF paper equation30 rather than pinned source L1',optimizer=dict(name='Adam',lr=.001,weight_decay=0.),updates=200,batch='full fitting subset488 records',checkpoint='endpoint200 only; no best/early stopping or scan',split=split['scope'],developer79='initialization equivalence only; no trained-head forward or trained fusion evaluation',initial_adapter='positive relative TCP modulation of old Bx2 route, algebraic difference form exact at TCP=.5; not original full PDF fusion',criteria=dict(identity='all610 TRAIN and79 DEV native baseline logits bitwise equal at zero initialization; original cached scores/route unchanged',gradients='MSE and fusion CE both reach each head with finite nonzero norms; no precheck update',target_learnability='both head holdout MSE strictly below respective fitting-subset constant-mean TCP baselines',relative_usefulness='on internal holdout exactly-one-correct cases, predicted-TCP selection strictly better than always-OCT and maximum-Softmax selection; exploratory, not significance'),limits=['Internal holdout upstream task-fitted, not OOF','Patient mapping UNKNOWN','Dry19 fitting source lacks wrong branch examples','No claim of current79 benefit or independence','Positive route modulation does not guarantee decision preservation after learning','No original PDF full-replication or new innovation claim'],real_fit_runs=1,no_test=True,no_gpu=True,no_original_model_forward=True,no_original_parameter_updates=True,no_search=True,stop='Stop after qualification; no full classification training or79 endpoint evaluation')
save('protocol.json',protocol);save('input_manifest.json',manifest)
save('pre_execution_serial_review.json',dict(source='PASS: pinned inputs and export provenance checked before run',logic='PASS: initialization and differentiability separate from fitted reliability and relative selection; holdout does not exclude upstream learning',unsupported_claims='PASS: no OOF, generalized correctness protection, accuracy improvement, or original PDF replication claimed',budget='one CPU fit200 updates only, no GPU or backbone'))
payload={n:sha(H/n) for n in ['prepare.py','reliability.py','run.py','protocol.json','input_manifest.json','split_locked.json','pre_execution_serial_review.json']}
save('payload_SHA256.json',payload)
print(json.dumps(dict(state='LOCKED',fit=len(fit),holdout=len(hold),fit_counts=split['fit_class_counts'],holdout_counts=split['holdout_class_counts'],updates=200,parameters=1538)))
