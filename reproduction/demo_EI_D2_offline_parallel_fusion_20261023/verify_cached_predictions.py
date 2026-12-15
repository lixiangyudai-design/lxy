"""Verify existing val predictions only. No model construction or forward/backward calls."""
from pathlib import Path
from datetime import datetime
import json,hashlib,sys
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];READS={}
sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
def sha(p):
 p=Path(p);v=hashlib.sha256(p.read_bytes()).hexdigest();READS[str(p)]=v;return v
def js(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def npz(p):sha(p);return np.load(p,allow_pickle=False)
def save(n,x):
 with (P/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def state_hash(items):
 h=hashlib.sha256()
 for n,t in sorted(items):
  x=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
sha(__file__);sha(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py')
AUD=ROOT/'reproduction/demo_D2_mechanism_patient_audit_20261023'
PAIR=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
D2=ROOT/'reproduction/demo_gate_readout_adaptation_20261022/verified_download/run/D2'
receipt=js(AUD/'capture_receipt.json');prior=js(AUD/'local_inputs_read.json');server_prior=js(AUD/'server_inputs_read.json')
assert sha(AUD/'captured.npz')==receipt['captured_sha256']==prior[str(AUD/'captured.npz')]
assert sha(D2/'best_mAP.pt')==receipt['D2_checkpoint_SHA256']==prior[str(D2/'best_mAP.pt')]
ck=torch.load(D2/'best_mAP.pt',map_location='cpu',weights_only=True)
assert ck['arm']=='D2' and ck['iteration']==735
reference=js(D2/'validation_step0735.json')
assert state_hash(ck['state_dict'].items())==reference['state_sha256']
history=[js(p) for p in sorted(D2.glob('validation_step*.json'))]
assert max(history,key=lambda x:x['metrics']['mAP'])['iteration']==735
e=npz(PAIR/'prepare/baseline_validation.npz');d=npz(D2/'validation_step0735.npz');a=npz(AUD/'captured.npz')
assert sha(D2/'validation_step0735.npz')==prior[str(D2/'validation_step0735.npz')]
base_recorded=[v for k,v in server_prior.items() if k.endswith('/demo_paired_screen_20261022/prepare/baseline_validation.npz')]
assert len(base_recorded)==1 and sha(PAIR/'prepare/baseline_validation.npz')==base_recorded[0]
assert np.array_equal(e['ids'],d['ids']) and np.array_equal(e['ids'],a['ids'])
assert np.array_equal(e['labels'],d['labels']) and np.array_equal(e['labels'],a['labels'])
assert np.array_equal(e['scores'],a['EI_scores']) and np.array_equal(d['scores'],a['D2_scores'])
ids=e['ids'];y=e['labels'];assert len(ids)==79 and len(set(ids.tolist()))==79
assert np.bincount(y,minlength=4).tolist()==[20,20,20,19]
assert list(CLASS_NAMES)==['no_amd','dry_amd','pcv','wet_amd']
mapping=js(ROOT/'datasplit/mapping_mmc-amd.json');annopath=ROOT/'datasplit/mmc-amd_val/anno.txt';sha(annopath)
anno=dict(l.split('\t') for l in annopath.read_text().splitlines() if l.strip())
assert set(ids)==set(anno) and all(mapping[anno[str(i)]]==int(t) for i,t in zip(ids,y))
metrics={};probs={}
for name,z in [('EI_MSRA',e['scores']),('D2_735',d['scores'])]:
 assert z.shape==(79,4) and np.isfinite(z).all()
 metrics[name]=evaluate(z,y)['metrics']['softmax']
 z=z.astype(np.float64);v=np.exp(z-z.max(1,keepdims=True));probs[name]=v/v.sum(1,keepdims=True)
 assert np.allclose(probs[name].sum(1),1,rtol=0,atol=1e-14)
assert metrics['EI_MSRA']['accuracy']==67/79 and metrics['D2_735']['accuracy']==65/79
assert abs(metrics['D2_735']['mAP']-reference['metrics']['mAP'])<1e-12
source=js(ROOT/'reproduction/demo_gate_readout_adaptation_20261022/verified_download/audit/source_manifest.json')
baseline=[dict(remote_path=k,recorded_sha256=v,current_local_checkpoint_rehash=False) for k,v in source.items() if k.endswith('/best_model.pkl')]
assert len(baseline)==1
np.savez_compressed(P/'verified_branch_probabilities.npz',ids=ids,labels=y,EI_logits=e['scores'],D2_logits=d['scores'],p_EI=probs['EI_MSRA'],p_D2=probs['D2_735'])
save('prediction_preflight.json',dict(time=datetime.now().astimezone().isoformat(),state='cache_verification_passed_waiting_for_lambda',
 class_order=list(CLASS_NAMES),samples=79,shape=[79,4],sample_ID_label_order_exact=True,
 captured_output_crosscheck_exact=True,D2_checkpoint_iteration=735,D2_checkpoint_sha256=sha(D2/'best_mAP.pt'),D2_best_mAP_selection_confirmed=True,
 baseline_checkpoint_provenance=baseline,baseline_provenance_limit='Original EI checkpoint is traced through existing source manifest and baseline exact-replay receipts, not reopened/reinferred this turn.',
 baseline_metrics=metrics,missing_required_input='User message truncated at 固定; lambda and remaining protocol not received',
 no_fusion_evaluated=True,no_training=True,no_model_inference=True,no_Test=True,no_server_connection=True))
save('input_SHA256.json',READS)
print(json.dumps({'state':'verified_waiting_for_lambda','samples':79,'baseline_correct':67,'D2_correct':65,'D2_best_iteration':735,'no_fusion_yet':True},ensure_ascii=False))
