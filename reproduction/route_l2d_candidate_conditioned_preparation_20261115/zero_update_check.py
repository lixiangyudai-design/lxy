"""Instantiate only two fresh9-scalar heads at zero; no autograd or optimizer."""
from pathlib import Path
import csv,hashlib,json,time
import numpy as np
import torch
from selector_snapshot import FixedActionSelector
from candidate_input import H,raw_view,normalize

O=Path(__file__).resolve().parent;T=time.perf_counter()
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def j(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
p=j(O/'matched_protocol.json');r=j(O/'preparation_receipt.json')
for f,sh in r['source_SHA256'].items():assert h(f)==sh,f
current=load(O/'prepared/current_candidate_views_ZERO_UPDATE.npz');training=load(O/'prepared/training_views_NOT_TRAINED.npz');norm=load(O/'prepared/fixed_scaling_NOT_TRAINED_WEIGHTS.npz')
original_hash={str(f):h(f) for f in (O/'prepared').iterdir() if f.is_file()}
torch.manual_seed(0);torch.set_num_threads(4)
checks=[]
for arm in ['R1','R2']:
    m=FixedActionSelector().eval();before={k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in m.state_dict().items()}
    assert sum(q.numel() for q in m.parameters())==9 and sum(q.numel() for q in m.buffers())==0
    assert all(torch.count_nonzero(q)==0 and q.grad is None for q in m.parameters())
    with torch.inference_mode():
        scores=m(torch.from_numpy(current['R1_R2_candidate_conditioned'].copy()))
        logits,adopt=m.choose(scores,torch.from_numpy(current['anchor_logits'].copy()),torch.from_numpy(current['fixed_candidate_logits'].copy()))
        auxscores=m(torch.from_numpy(training['all_action_inputs'].copy()))
        auxlogits,auxadopt=m.choose(auxscores,torch.from_numpy(training['all_action_anchor_logits'].copy()),torch.from_numpy(training['all_action_candidate_logits'].copy()))
    assert torch.count_nonzero(scores)==0 and not adopt.any()
    assert torch.equal(logits,torch.from_numpy(current['anchor_logits']))
    assert torch.count_nonzero(auxscores)==0 and not auxadopt.any()
    assert torch.equal(auxlogits,torch.from_numpy(training['all_action_anchor_logits']))
    after={k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in m.state_dict().items()};assert before==after
    assert all(q.grad is None for q in m.parameters())
    X=training[arm+'_inputs'].astype(float);gain=training[arm+'_gains'];weights=training[arm+'_weights']
    gradient=np.r_[-.5*(X.T@(weights*gain)),-.5*np.sum(weights*gain)]
    assert gradient.shape==(9,) and np.isfinite(gradient).all() and np.linalg.norm(gradient)>0
    checks.append(dict(arm=arm,parameters=9,buffers=0,
        current610_logits_bitwise_equal_anchor=True,all1464_action_rows_keep=True,
        action_score_all_zero=True,parameter_hashes_before=before,parameter_hashes_after=after,
        parameters_unchanged=True,all_gradients_None=True,
        analytical_initial_loss=float(np.log(2)*weights.sum()),analytical_initial_gradient=gradient.tolist(),
        analytical_initial_gradient_norm=float(np.linalg.norm(gradient)),
        analytical_not_autograd=True))

assert abs(checks[0]['analytical_initial_gradient'][-1]-checks[1]['analytical_initial_gradient'][-1])<1e-14
for f,sh in original_hash.items():assert h(f)==sh
for f,sh in r['source_SHA256'].items():assert h(f)==sh
# Matched old26 design rank, for descriptive comparison only.
src=load(next(Path(k) for k in r['source_SHA256'] if Path(k).name=='fixed_input_views_TRAIN_SOURCE_ONLY.npz'))
lookup={str(v):i for i,v in enumerate(src['record_ids'])}
idx=np.array([lookup[str(v)] for v in training['R1_record_ids']])
old=src['SCORES_PLUS_CLS'][idx].astype(float);oldsv=np.linalg.svd(np.column_stack((old,np.ones(len(old)))),compute_uv=False)
wj('zero_update_receipt.json',dict(state='PASS_ZERO_UPDATE_INITIALIZATION_ONLY',
    heads=checks,torch_version=torch.__version__,device='CPU',
    model_scope='Two newly initialized selector heads only; no EI or fixed-candidate model loaded',
    original_model_forward=0,new_zero_head_forward=4,autograd=0,optimizer_instances=0,training_updates=0,
    heldout_metrics_computed=False,DEV79=False,Test=False,GPU=False,
    prepared_inputs_unchanged=True,old_sources_unchanged=True,
    R0_same26_design_rank=int(np.linalg.matrix_rank(np.column_stack((old,np.ones(len(old)))))),R0_same26_singular_values=oldsv.tolist(),
    autograd_path_check='NOT_RUN: analytic affine-softplus derivative checked; must not describe as autograd verification',
    elapsed_seconds=time.perf_counter()-T))
print(json.dumps({'state':'PASS_ZERO_UPDATE_ONLY','checks':[{k:q[k] for k in ['arm','parameters','current610_logits_bitwise_equal_anchor','all1464_action_rows_keep','analytical_initial_gradient_norm']} for q in checks],
    'autograd':0,'updates':0,'R0_same26_rank':int(np.linalg.matrix_rank(np.column_stack((old,np.ones(len(old))))))},ensure_ascii=True,indent=2))
