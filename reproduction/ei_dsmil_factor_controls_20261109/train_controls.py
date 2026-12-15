"""Two fixed controls only; reuse matched CLS/MEAN_QUERY endpoints. No79/Test."""
from pathlib import Path
import json,time,os,csv,hashlib,subprocess,traceback,gc
import numpy as np
import torch
import train_common as C
from factor_readouts import FactorReadout
from readouts import dual_loss
H=Path(__file__).resolve().parent;OLD=H.parent/'ei_dsmil_controlled_readout_run_20261109';START=time.monotonic();ARM=None;STEP=0;MODEL=None
def main():
 global ARM,STEP,MODEL
 C.save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Two factor controls200updates each; reuse old CLS and MEAN_QUERY; no original EI'))
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied'
 protocol=C.read(H/'factor_protocol.json');manifest=C.read(H/'source_manifest.json');split=C.read(H/'split_locked.json');schedule=C.read(H/'fixed_batch_schedule.json')
 for n,w in C.read(H/'payload_SHA256.json').items():assert C.sha(H/n)==w,n;C.INPUTS[str(H/n)]=w
 import single_label_metrics
 C.EVALUATE=single_label_metrics.evaluate
 data=C.Cache('train',manifest);fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert data.meta['ids'][fit].tolist()==split['fit_ids'] and data.meta['ids'][hold].tolist()==split['holdout_ids']
 assert len(schedule['batches'])==200 and all(len(b)==8 and set(b)<=set(fit) for b in schedule['batches'])
 assert C.sha(H/'fixed_batch_schedule.json')==protocol['schedule_SHA256']
 # Reuse only exact protocol/source/schedule/checkpoint-qualified endpoints.
 old_protocol=C.read(OLD/'execution_protocol.json');old_complete=C.read(OLD/'completed.json')
 assert old_complete['state']=='completed' and old_complete['updates_per_arm']=={'CLS':200,'MEAN_QUERY':200,'FULL':200}
 for n in ['readouts.py','precision_safe_dsmil.py','pinned_dsmil.py','split_locked.json','fixed_batch_schedule.json','single_label_metrics.py']:
  assert C.sha(H/n)==C.sha(OLD/n),n;C.INPUTS[str(OLD/n)]=C.sha(OLD/n)
 refs={};bundles={}
 for mode in ['CLS','MEAN_QUERY']:
  receipt=C.read(OLD/f'{mode}_completed.json');cp=OLD/receipt['checkpoint']
  assert C.sha(cp)==receipt['sha256'];C.INPUTS[str(cp)]=receipt['sha256']
  bundles[mode]=torch.load(cp,map_location='cpu',weights_only=True)
  with np.load(OLD/f'{mode}_step0200.npz',allow_pickle=False) as z:
   assert np.array_equal(z['ids'],data.meta['ids'][hold]) and np.array_equal(z['labels'],data.meta['labels'][hold])
  C.INPUTS[str(OLD/f'{mode}_step0200.npz')]=C.sha(OLD/f'{mode}_step0200.npz')
  refs[mode]=C.read(OLD/f'{mode}_step0200.json')
 torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda');results={};grads=[]
 with (H/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
  log=csv.DictWriter(f,fieldnames=['arm','step','loss','seconds']);log.writeheader()
  for ARM in ['PATCH_MEAN','UNIFORM']:
   STEP=0
   with torch.random.fork_rng(devices=[]):torch.manual_seed(0);MODEL=FactorReadout(ARM)
   reference='CLS' if ARM=='PATCH_MEAN' else 'MEAN_QUERY'
   initial=C.state(MODEL);assert initial==bundles[reference]['initial_sha256'],'Initial state mismatch'
   total=sum(p.numel() for p in MODEL.parameters());active=sum(p.numel() for p in MODEL.parameters() if p.requires_grad)
   assert (total,active)==((261088,261088) if ARM=='PATCH_MEAN' else (260624,30736))
   frozen={n:p.detach().clone() for n,p in MODEL.named_parameters() if not p.requires_grad}
   MODEL.cuda();C.evaluation(MODEL,data,hold,weights,'step0000');MODEL.train()
   opt=torch.optim.Adam([p for p in MODEL.parameters() if p.requires_grad],lr=0.001,weight_decay=0)
   for STEP,idx in enumerate(schedule['batches'],1):
    b,y=data.batch(idx,ARM,'cuda');opt.zero_grad(set_to_none=True);out=MODEL(b)
    if STEP==1:assert all(torch.equal(out[k],b['baseline_logits']) for k in ['bag','aux','evaluation'])
    loss=dual_loss(out,y,weights);assert torch.isfinite(loss);loss.backward()
    for n,p in MODEL.named_parameters():
     if p.requires_grad:assert p.grad is not None and torch.isfinite(p.grad).all(),n
     else:assert p.grad is None,n
     if STEP<=2:grads.append(dict(arm=ARM,step=STEP,parameter=n,active=p.requires_grad,norm=None if p.grad is None else float(p.grad.double().norm())))
    if ARM=='PATCH_MEAN' and STEP==2:
     for k in ['0','1']:assert sum(float(p.grad.double().norm()) for n,p in MODEL.named_parameters() if n.startswith('branches.'+k+'.hidden.'))>0
    opt.step();log.writerow(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START));f.flush()
    if STEP in [1,2,50,100,150,200]:print(json.dumps(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START)),flush=True)
   opt.zero_grad(set_to_none=True);results[ARM]=C.evaluation(MODEL,data,hold,weights,'step0200');MODEL.cpu()
   assert all(torch.equal(p,frozen[n]) for n,p in MODEL.named_parameters() if not p.requires_grad)
   if ARM=='UNIFORM':assert all(torch.equal(p,bundles['MEAN_QUERY']['state_dict'][n]) for n,p in MODEL.state_dict().items() if '.instance.' in n),'max branch differs'
   path=H/f'{ARM}_checkpoint0200.pt';assert not path.exists()
   torch.save(dict(state_dict=MODEL.state_dict(),mode=ARM,step=200,initial_sha256=initial,final_sha256=C.state(MODEL)),path)
   C.save(f'{ARM}_completed.json',dict(state='completed',updates=200,checkpoint=path.name,sha256=C.sha(path),registered_parameters=total,active_parameters=active,frozen_query_unchanged=True,initial_same_as_reference=True))
   del opt;MODEL=None;gc.collect();torch.cuda.empty_cache()
 with (H/'initial_gradients.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(grads[0]));w.writeheader();w.writerows(grads)
 assert all(C.sha(p)==w for p,w in C.INPUTS.items())
 C.save('completed.json',dict(state='completed',updates={'PATCH_MEAN':200,'UNIFORM':200},results=results,reused=refs,reference_checkpoints_verified=True,initial_states_exactly_matched=True,inputs_unchanged=True,original_EI_loaded=False,original_mean_and_module2_kept=True,trained79_evaluation='NOT_RUN_BY_PROTOCOL',Test_access=False,search=False,extension=False,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),inputs=C.INPUTS,next='STOP; analyze two factor comparisons, no automatic next experiment',keep_server_on=True))
 print('COMPLETED_TWO_FACTOR_CONTROLS',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  if MODEL is not None and not (H/'failure_state.pt').exists():torch.save(dict(state_dict=MODEL.cpu().state_dict(),arm=ARM,last_attempted_step=STEP),H/'failure_state.pt')
  C.save('failed.json',dict(state='failed',arm=ARM,last_attempted_step=STEP,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
