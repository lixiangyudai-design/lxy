from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json
H=Path(__file__).resolve().parent;OLD=H.parent/'tmf_class_identity_paired_control_20261105'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
expected={str(Path(p).resolve()):s for s,p in [l.split('  ',1) for l in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()]}
p=js(OLD/'protocol.json');done=js(OLD/'completed.json');verify=js(OLD/'verification_and_review.json');assert done['state']=='completed' and verify['status']=='VERIFIED'
paths=dict(previous_predictions=str(OLD/'predictions_TRAIN_source_only.npz'),previous_completed=str(OLD/'completed.json'),previous_verification=str(OLD/'verification_and_review.json'),train_baseline=p['paths']['train_baseline'],val_baseline=p['paths']['val_baseline'],split=p['paths']['split'],previous_model=str(OLD/'model.py'))
manifest={s:expected[str(Path(s).resolve())] for s in paths.values()};assert all(sha(s)==h for s,h in manifest.items())
with (H/'model.py').open('xb') as f:f.write((OLD/'model.py').read_bytes())
with (H/'split_locked.json').open('xb') as f:f.write(Path(paths['split']).read_bytes())
protocol=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),paths=paths,class_order=p['class_order'],model='byte-identical previous ORDERED_CLASS16-parameter calibration',parameters=16,seed=0,features='same3 confidence descriptors +4 fixed-order class probabilities per branch',initialization='same zero correction, pmax prior, neutral route',optimizer=p['optimizer'],updates=200,batch='same full fitting488 records forwarded; loss selects81 exactly-one-correct pairs',target='t_i=b_i,CFP-b_i,OCT in{-1,+1} for exactly-one-correct TRAIN pairs only',loss='mean softplus(-t*(logit(q_CFP)-logit(q_OCT))) over81 fitting pairs; no added BCE/MSE/temperature/margin',change='loss/supervision only; masked effective pairs are part of this loss, not a new data split',checkpoint='end200 only, no best checkpoint or early stopping',criteria=dict(selection='strictly more correct choices than maximumSoftmax18/24 and previous16-MSE18/24 and sorted-control18/24',Brier='both branch binary Brier strictly lower than maximumSoftmax, as previous protection gate'),limits=['q is now a ranking score, not guaranteed calibrated correctness probability','Both-correct and both-wrong pairs have no supervised winner','122 repeatedly used internal development; upstream fitted all610, not OOF','Dry true-class branch errors absent in TRAIN','Patient independence UNKNOWN','No original-TMF full replication or new-innovation claim'],no_gpu=True,no_test=True,no_original_model_forward=True,no_trained_DEV79_evaluation=True,fit_runs=1,stop='Stop after200; no extension, new objective or DEV79 endpoint')
save('protocol.json',protocol);save('input_manifest.json',manifest)
save('pre_execution_review.json',dict(source='PASS previous prediction/model/split hashes verified',logic='PASS exact same ordered model; directional loss uses only training preferences, no artificial winner for tied correctness',unsupported_claims='PASS ranking and calibration distinguished; reused development and sparse labels explicit',decision='ONE_CPU_RANKING_FIT_ONLY'))
save('payload_SHA256.json',{s:sha(H/s) for s in ['prepare.py','run.py','model.py','protocol.json','input_manifest.json','split_locked.json','pre_execution_review.json']})
print(json.dumps(dict(state='LOCKED',parameters=16,updates=200,source_model_byte_identical=sha(H/'model.py')==sha(OLD/'model.py'),optimizer=protocol['optimizer'])))
