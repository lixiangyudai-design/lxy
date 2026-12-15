"""Independent local audit of real79 exact initialization and discarded gradient smoke."""
import json,hashlib,tarfile,sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(P));sys.path.insert(0,str(ROOT))
from class_conditioned_gate import ClassConditionedReadout
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo
from reproduction.shared_gate_control_20261019 import tensor_hash
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'prepare_small.tar.gz')=='dfc347e7378efa09f388bd3d410052738068c78242feb73c82e6ed96e9f2aecb'
D=P/'verified_download';D.mkdir()
with tarfile.open(P/'prepare_small.tar.gz','r:gz') as t:
    for member in t.getmembers():
        target=(D/member.name).resolve();assert target.is_relative_to(D.resolve()) and member.isfile()
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(t.extractfile(member).read())
pre=json.loads((D/'prepare/passed.json').read_text(encoding='utf8'))
assert (D/'prepare.exit').read_text().strip()=='0' and not (D/'prepare/failed.json').exists()
assert pre['state']=='passed' and pre['initial_max_logit_difference']==pre['initial_max_probability_difference']==0
assert pre['initial_prediction_changes']==0 and pre['all79_initial_logits_exact']
a=np.load(D/'prepare/initialization_validation.npz',allow_pickle=False)
old=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
original=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
for k in ['ids','labels','scores']:assert np.array_equal(a[k],original[k])
assert np.array_equal(a['weights'],np.ones((79,4,3)))
ck=torch.load(old/'run/demo/best_head.pt',map_location='cpu',weights_only=True)
demo=BimodalDeMo().requires_grad_(False).eval();demo.load_state_dict(ck['state_dict'],strict=True)
model=ClassConditionedReadout(demo)
saved=torch.load(D/'initial_readout.pt',map_location='cpu',weights_only=True)
assert not saved['trained'];model.load_state_dict(saved['state_dict'],strict=True)
assert tensor_hash(model.state_dict().items())==pre['initial_readout_state_sha256']
assert sha(D/'initial_readout.pt')==pre['initial_readout_file_sha256']
assert sum(p.numel() for p in model.parameters() if p.requires_grad)==6572
assert torch.count_nonzero(model.gate.net[-1].weight)==torch.count_nonzero(model.gate.net[-1].bias)==0
for n,t in model.frozen_bn.state_dict().items():assert torch.equal(t,demo.bottleneck.state_dict()[n])
for n,t in model.frozen_classifier.state_dict().items():assert torch.equal(t,demo.classifier.state_dict()[n])
for name in ['net.2.weight','net.2.bias']:assert pre['gradient_norms'][0][name]>0
assert all(v>0 for v in pre['gradient_norms'][1].values())
for k in ['frozen_parameters_buffers_unchanged','frozen_BN_eval_during_training_and_validation','source_inputs_unchanged',
          'train_val_pair_and_individual_modality_disjoint','no_Test','smoke_state_discarded']:
    assert pre[k] is True
cfg=json.loads((P/'config.json').read_text(encoding='utf8'))
review={'state':'passed','time':datetime.now().astimezone().isoformat(),'executor':'current main agent serial',
    'source_review':'Actual heads1 CFP64/OCT64/Joint64 layout and192->frozenBN->classifier confirmed; no residual call.',
    'independent_preflight_review':'79IDs/labels/logits exactly equal; weights ones; maximumlogit/probabilitydifference0; no label changes.',
    'gradient_and_frozen_review':'CPU and realtrain smoke lastlayer nonzero firststep; allgate gradients nonzero secondstep; frozenBN/readout unchanged; smoke discarded.',
    'selection_review':'Unrestricted max-softmax-mAP checkpoint and threshold-qualified candidate saved separately; all11points reported; no post-hoc tuning.',
    'acceptance':cfg['acceptance'],'config_sha256':sha(P/'config.json'),
    'unknown_review':'Extra warmstart1470budget and reused79validation; no independent generalization, significance or novelty claim.',
    'authorized_action':'One gate-only1470update run; no Test, no retries, no hyperparameter scan, no shutdown.'}
with (P/'formal_launch_review.json').open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
print(json.dumps(review,ensure_ascii=False))
