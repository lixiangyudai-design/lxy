"""Fixed coefficient checkpoint decomposition and zero-update gradient audit."""
from pathlib import Path
import os,json,time,csv,hashlib,traceback,subprocess
import numpy as np
import torch
import train_common as C
from factor_readouts import FactorReadout
from readouts import dual_loss
H=Path(__file__).resolve().parent;OLD=H.parent/'ei_dsmil_factor_controls_20261109';START=time.monotonic()
def save(n,x):C.save(n,x)
def main():
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Existing115checkpoint fixed half-coefficient branch removal; no optimizer or updates'))
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied'
 protocol=C.read(H/'protocol.json');manifest=C.read(H/'source_manifest.json');split=C.read(H/'split_locked.json')
 for n,w in C.read(H/'payload_SHA256.json').items():assert C.sha(H/n)==w,n;C.INPUTS[str(H/n)]=w
 for n in ['factor_readouts.py','readouts.py','precision_safe_dsmil.py','pinned_dsmil.py','single_label_metrics.py','split_locked.json']:
  assert C.sha(H/n)==C.sha(OLD/n),n;C.INPUTS[str(OLD/n)]=C.sha(OLD/n)
 prior=C.read(OLD/'completed.json');receipt=C.read(OLD/'UNIFORM_completed.json');cp=OLD/receipt['checkpoint']
 assert prior['state']=='completed' and prior['updates']['UNIFORM']==200 and C.sha(cp)==receipt['sha256']
 C.INPUTS[str(cp)]=receipt['sha256'];bundle=torch.load(cp,map_location='cpu',weights_only=True)
 import single_label_metrics
 C.EVALUATE=single_label_metrics.evaluate
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 data=C.Cache('train',manifest);hold=np.array(split['holdout_indices']);fit=np.array(split['fit_indices'])
 assert data.meta['ids'][hold].tolist()==split['holdout_ids']
 with torch.random.fork_rng(devices=[]):torch.manual_seed(0);model=FactorReadout('UNIFORM')
 model.load_state_dict(bundle['state_dict'],strict=True);before=C.state(model);assert before==bundle['final_sha256']
 model=model.cuda().eval();allb=[];allm=[];allz=[]
 with torch.inference_mode():
  for start in range(0,len(hold),8):
   b,y=data.batch(hold[start:start+8],'UNIFORM','cuda');r=model(b)
   allb.append(r['bag_increment'].cpu().numpy());allm.append(r['aux_increment'].cpu().numpy());allz.append(r['evaluation'].cpu().numpy())
 db=np.concatenate(allb);dm=np.concatenate(allm);dual=np.concatenate(allz);base=data.meta['baseline_logits'][hold];ys=data.meta['labels'][hold];ids=data.meta['ids'][hold]
 p=OLD/'UNIFORM_step0200.npz';C.INPUTS[str(p)]=C.sha(p)
 with np.load(p,allow_pickle=False) as z:assert np.array_equal(ids,z['ids']) and np.array_equal(ys,z['labels']) and np.array_equal(dual,z['logits']),'115 endpoint not exact'
 assert int((dual.argmax(1)==ys).sum())==115
 # Both removals retain each remaining component's original 0.5 evaluation coefficient.
 conditions=dict(BASE=base,MEAN_ONLY_HALF=base+db*0.5,MAX_ONLY_HALF=base+dm*0.5,DUAL_HALF=dual)
 assert np.array_equal(base+(db+dm)*0.5,dual)
 metrics={}
 for name,z in conditions.items():
  metrics[name]=single_label_metrics.evaluate(z,ys)['metrics']['softmax']
  with (H/f'{name}.npz').open('xb') as f:np.savez_compressed(f,ids=ids,labels=ys,logits=z)
 with (H/'branch_increments.npz').open('xb') as f:np.savez_compressed(f,ids=ids,labels=ys,baseline_logits=base,delta_mean=db,delta_max=dm)
 save('metrics.json',metrics)
 # Check the actual gradient blocks at the existing endpoint, without updating it.
 b,y=data.batch(fit[:8],'UNIFORM','cuda');out=model(b);w=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda')
 from torch.nn import functional as F
 losses=dict(dual=dual_loss(out,y,w),mean=0.5*F.cross_entropy(out['bag'],y,weight=w),max=0.5*F.cross_entropy(out['aux'],y,weight=w))
 named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
 grads={k:torch.autograd.grad(v,[p for n,p in named],retain_graph=True,allow_unused=True) for k,v in losses.items()}
 rows=[];maxdiff=0
 for i,(n,p) in enumerate(named):
  block='mean' if '.bag.fcc.' in n else 'max';assert ('.instance.fc.0.' in n) if block=='max' else True
  other='max' if block=='mean' else 'mean';a=grads['dual'][i];own=grads[block][i];cross=grads[other][i]
  assert a is not None and own is not None and torch.isfinite(a).all() and torch.isfinite(own).all()
  assert cross is None or torch.count_nonzero(cross)==0
  diff=float((a-own).abs().max());assert diff==0
  maxdiff=max(maxdiff,diff);rows.append(dict(parameter=n,block=block,dual_grad_norm=float(a.double().norm()),own_grad_norm=float(own.double().norm()),cross_gradient_zero=True,dual_vs_own_max_difference=diff))
 assert all(p.grad is None for p in model.parameters()) and C.state(model)==before
 with (H/'gradient_block_audit.csv').open('x',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 assert all(C.sha(p)==v for p,v in C.INPUTS.items())
 save('completed.json',dict(state='completed',original115_logits_exact=True,conditions=list(conditions),coefficient_mean=0.5,coefficient_max=0.5,normalization_or_weight_search=False,gradient_blocks_independent=True,gradient_max_difference=maxdiff,parameter_state_before=before,parameter_state_after=C.state(model),parameters_unchanged=True,optimizer_instances=0,updates=0,original_EI_loaded=False,trained79_evaluation='NOT_RUN',Test_access=False,inputs_unchanged=True,inputs=C.INPUTS,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),scope='Frozen branch deletion; not newly trained unit-coefficient standalone models',keep_server_on=True,next='STOP; report mean/max contributions and tradeoffs only'))
 print(json.dumps({k:dict(correct=int((conditions[k].argmax(1)==ys).sum()),mAP=v['mAP'],F1=v['F1'],recall=v['recall']) for k,v in metrics.items()}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,next='STOP_NO_RETRY'));raise
