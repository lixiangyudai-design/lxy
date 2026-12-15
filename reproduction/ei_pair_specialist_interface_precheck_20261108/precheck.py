"""CPU initialization, gradient and direct-probability metric tests; no updates."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,importlib.util,json,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from specialist import PairSpecialist,redistribute
from probability_metrics import evaluate_probabilities
H=Path(__file__).resolve().parent;R=H.parent.parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def softmax(z):
 z=np.asarray(z,dtype=np.float64);s=z-z.max(1,keepdims=True);p=np.exp(s);return p/p.sum(1,keepdims=True)

def main():
 torch.set_num_threads(4)
 save('started.json',dict(scope='Initialization/gradient-only CPU precheck',optimizer_instances=0,updates=0))
 sources={};features={};bp={}
 for s,digest in [('train','17eaed7e66efe2ffcdbd564328ea3617219a02be4613fcd83f37b7723f9b0637'),('val','1e21c0b500544c4f7268d9c7a6be715bc72e0718bdd2462e3ba34e36f3aba742')]:
  path=R/f'reproduction/ei_local_response_probe_20261106/{s}_baseline_reference.npz';assert sha(path)==digest;sources[s]=arr(path)
  x=arr(R/f'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_{s}_CLS.npz');assert all(np.array_equal(x[k],sources[s][k]) for k in ['ids','labels'])
  features[s]=torch.from_numpy(np.concatenate([x['cfp'],x['oct_mean']],1));bp[s]=softmax(sources[s]['baseline_logits'])
 split=read(R/'reproduction/ei_local_response_probe_20261106/split_locked.json');fit=np.array(split['fit_indices']);assert sources['train']['ids'][fit].tolist()==split['fit_ids']
 metric_source=R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py';READS[str(metric_source)]=sha(metric_source);assert sha(metric_source)=='8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'
 spec=importlib.util.spec_from_file_location('historical_metrics',metric_source);historical=importlib.util.module_from_spec(spec);spec.loader.exec_module(historical)
 rng=torch.get_rng_state().clone();model=PairSpecialist().cpu().eval();assert torch.equal(rng,torch.get_rng_state());before=state(model);assert sum(p.numel() for p in model.parameters())==1537
 checks=[];outputs={};measurements={}
 for s in ['train','val']:
  with torch.no_grad():out=model(features[s],torch.from_numpy(bp[s])).numpy()
  assert np.array_equal(out,bp[s]);assert np.array_equal(out.argmax(1),sources[s]['baseline_logits'].argmax(1))
  previous=historical.evaluate(sources[s]['baseline_logits'],sources[s]['labels'])['metrics']['softmax'];new=evaluate_probabilities(out,sources[s]['labels'])
  assert set(previous)==set(new)
  for k in previous:assert np.array_equal(np.asarray(previous[k]),np.asarray(new[k])),(s,k)
  count=int((out.argmax(1)==sources[s]['labels']).sum());assert count==(559 if s=='train' else 70)
  checks.append(dict(split=s,N=len(out),probabilities_bitwise_equal=True,max_probability_difference=0.,predictions_identical=True,correct=count,all_metrics_exact=True,probability_row_sum_max_error=float(np.abs(out.sum(1)-1).max())))
  outputs[s]=out;measurements[s]=new
 # Mixed original-sized evaluation batches and single records reproduce the
 # same initial probability array, not just one full-batch invocation.
 for s in ['train','val']:
  with torch.no_grad():batched=torch.cat([model(features[s][i:i+8],torch.from_numpy(bp[s][i:i+8])) for i in range(0,len(bp[s]),8)]).numpy()
  assert np.array_equal(batched,bp[s])
 # Gradient only on the349 true PCV/wet fit records. No label used for routing.
 pair=fit[np.isin(sources['train']['labels'][fit],[2,3])];assert len(pair)==349
 xf=features['train'][pair].clone().requires_grad_(True);pf=torch.from_numpy(bp['train'][pair]).clone().requires_grad_(True)
 out=model(xf,pf);conditional=out[:,2]/out[:,2:4].sum(1);target=torch.from_numpy((sources['train']['labels'][pair]==2).astype(np.float64))
 loss=F.binary_cross_entropy(conditional,target);assert torch.isfinite(loss);loss.backward();grads=[]
 for name,p in model.named_parameters():
  assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
  grads.append(dict(parameter=name,shape=list(p.shape),norm=float(p.grad.norm()),finite=True,nonzero=True))
 assert xf.grad is None and pf.grad is None
 model.zero_grad(set_to_none=True);assert state(model)==before and all(p.grad is None for p in model.parameters())
 # Synthetic delta stress, not trained candidate evaluation or threshold search.
 synt=torch.tensor([[.1,.2,.6,.1],[.1,.2,.1,.6],[.7,.1,.15,.05],[.1,.7,.1,.1],[.35,.05,.36,.24],[1.,0.,0.,0.]],dtype=torch.float64)
 ds=torch.tensor([0.,1e6,-1e6,50.,-50.,1e6],dtype=torch.float64);stress=redistribute(synt,ds)
 assert torch.isfinite(stress).all() and (stress>=0).all() and (stress<=1).all()
 assert torch.allclose(stress.sum(1),synt.sum(1),rtol=0,atol=2e-16)
 outside=~torch.isin(synt.argmax(1),torch.tensor([2,3]));assert torch.equal(stress[outside],synt[outside])
 assert torch.equal(stress[:,:2],synt[:,:2])
 # A movement can change an original pair-class winner to another class in a
 # new sample. Preserve this known limitation rather than claim universal guard.
 counter=torch.tensor([[.35,.05,.36,.24]],dtype=torch.float64)
 move=redistribute(counter,torch.tensor([np.log(.24/.36)],dtype=torch.float64))
 assert counter.argmax(1).item()==2 and move.argmax(1).item()==0
 save('initialization_checks.json',checks);save('initial_metrics.json',measurements);save('gradient_check.json',dict(fit_pair_records=349,PCV=115,wet=234,binary_loss=float(loss.detach()),gradients=grads,original_input_gradients_None=True,parameters_before=before,parameters_after=state(model),all_grads_cleared=True,optimizer_instances=0,updates=0))
 save('numerical_stress.json',dict(synthetic_only=True,finite_nonnegative=True,row_mass_max_error=float((stress.sum(1)-synt.sum(1)).abs().max()),outside_baseline_predictions_unchanged=True,no_amd_dry_components_unchanged=True,
  universal_pair_argmax_protection=False,counterexample_original=counter.tolist(),counterexample_result=move.tolist(),notes='No original-correct PCV/wet sample protection guarantee after learning;explicit mass conservation alone is insufficient'))
 with (H/'initial_outputs.npz').open('xb') as f:np.savez_compressed(f,train_ids=sources['train']['ids'],train_probabilities=outputs['train'],val_ids=sources['val']['ids'],val_probabilities=outputs['val'])
 # Verify saved outputs and source preservation, not a repeated model fit.
 with np.load(H/'initial_outputs.npz',allow_pickle=False) as z:assert np.array_equal(z['val_probabilities'],bp['val']) and np.array_equal(z['train_probabilities'],bp['train'])
 assert all(sha(k)==v for k,v in READS.items()) and state(model)==before
 save('completion_and_serial_review.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),state='INITIAL_INTERFACE_PASS_ONLY',parameters=1537,
  source_review='PASS:pinned current cache and original metricSHA,labels andIDs aligned,no original model instantiated',logic_review='PASS:actual zero-init probabilities andallmetrics bitwise equal;349fitonlygradientsfinite;stable extreme synthetic deltas checked',
  unsupported_claim_review='PASS:no training,newaccuracy,universal correctdecisionprotection,clinical evidence orinnovation claimed',
  original_model_forwards=0,new_head_forward_backward_only=True,optimizer_instances=0,parameter_updates=0,Test_access=False,seconds=time.monotonic()-START,inputs=READS,next='STOP;fix training/control protocol before any fit'))
 print(json.dumps(dict(state='INITIAL_INTERFACE_PASS_ONLY',parameters=1537,checks=checks,gradient_norms=grads,parameter_updates=0)))

if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(error=str(e),traceback=traceback.format_exc(),next='STOP_NO_AUTO_RETRY'));raise
