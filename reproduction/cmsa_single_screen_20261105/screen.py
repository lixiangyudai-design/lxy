"""Exactly one fixed CMSA147 screen, frozen upstream, no Test or search."""
from pathlib import Path
import csv,hashlib,importlib.util,json,os,sys,time,traceback
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from adapter_runtime import IsolatedBottleneckCMSA
from cmsa_engine import ReplayEngine
STAGE='provenance';UPDATES=0;START=time.monotonic();READS={}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()

def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def state(m,buffers_only=False):
 h=hashlib.sha256();items=m.named_buffers() if buffers_only else m.state_dict().items()
 for n,t in sorted(items):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def main():
 global STAGE,UPDATES
 from reproduce import seed_all
 from data import build_dataloader
 from nets.optimizer import Optimizer
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),time_unix=time.time(),seed=0,max_updates=147,validation_steps=[0,147]))
 p=read(H/'run_config.json');expected=read(H/'input_manifest.json')
 for path,want in expected.items():assert sha(path)==want,path;READS[path]=want
 for n,want in read(H/'payload_SHA256.json').items():assert sha(H/n)==want,n;READS[str(H/n)]=want
 assert p['max_updates']==147 and p['validation_steps']==[0,147] and p['seed']==0
 pre=read(p['gradient_precheck']);assert pre['state']=='completed' and pre['initial_gradient_path_pass'] and pre['training_updates']==0
 cfg=read(p['configuration']);q=read(p['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0;tp['inter_val']=147
 for k,v in p['optimizer'].items():assert tp[k]==v,(k,tp[k],v)
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=10*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 mapping=read(cfg['paths']['mapping_path']);assert [mapping[k] for k in p['class_order']]==[0,1,2,3]
 tids={r for r,_ in train.dataset.lst};vids={r for r,_ in val.dataset.lst}
 assert len(tids)==610 and len(vids)==len(val.dataset)==79 and not tids&vids and len(train.dataset.lst)==1168
 assert Counter(label for _,label in train.dataset.lst)==Counter({k:292 for k in p['class_order']})
 STAGE='load_frozen_current_baseline'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt');model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 cp=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True);assert cp['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(cp['adapter_state'],strict=True)
 before=state(model);assert before==p['original_model_state']
 cpu_rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state_all();op=IsolatedBottleneckCMSA().cuda().float().eval();op.requires_grad_(True)
 assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(gpu_rng,torch.cuda.get_rng_state_all()))
 assert sum(v.numel() for v in op.parameters())==236097
 op_before=state(op);buf_before=state(op,True);engine=ReplayEngine(model,op);torch.cuda.reset_peak_memory_stats()
 with np.load(p['reference_outputs'],allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
 assert [r for r,_ in val.dataset.lst]==ref['ids'].tolist()
 spec=importlib.util.spec_from_file_location('unified_metrics',p['metrics_source']);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
 def checkpoint(step,opt=None):
  f=H/f'cmsa_step{step:04d}.pt';assert not f.exists()
  torch.save(dict(step=step,seed=0,operator_initialization_seed=20261105,cmsa_state={n:v.detach().cpu().clone() for n,v in op.state_dict().items()},config_sha256=sha(H/'run_config.json'),original_model_state=before,base_checkpoint_sha256=q['base_checkpoint_sha256'],MSRA_checkpoint_sha256=q['current_adapter_reference']['sha256'],optimizer_state=None if opt is None else opt.optim.state_dict()),f)
  return sha(f)
 validation={}
 def evaluate(step):
  op.eval();out=[];cfp=[];octs=[];routes=[];ids_all=[];ys=[];counts=[];mean_out=[]
  with torch.inference_mode():
   for ids,xs,y in val:
    rows,paths,first=engine.capture(val,ids,xs);r=engine.forward(rows,paths,strict_zero=(step==0));out.append(r['median'].float().cpu().numpy());mean_out.append(r['mean'].float().cpu().numpy());cfp.append(r['CFP'].float().cpu().numpy());octs.append(r['OCT'].float().cpu().numpy());routes.append(r['route'].float().cpu().numpy());ids_all+=list(ids);ys+=y.tolist();counts+=r['counts']
  z=np.concatenate(out);y=np.array(ys);assert ids_all==ref['ids'].tolist() and np.array_equal(y,ref['labels']) and np.array_equal(counts,ref['counts'])
  if step==0:assert np.array_equal(z,ref['median']) and np.array_equal(np.concatenate(mean_out),ref['mean'])
  m=mm.evaluate(z,y)['metrics']['softmax'];validation[step]=m
  with (H/f'validation_step{step:04d}.npz').open('xb') as f:np.savez_compressed(f,ids=np.array(ids_all),labels=y,counts=np.array(counts),logits=z,CFP=np.concatenate(cfp),OCT=np.concatenate(octs),route=np.concatenate(routes),native_mean_fusion=np.concatenate(mean_out))
  save(f'validation_step{step:04d}.json',dict(step=step,metrics=m,correct=int((z.argmax(1)==y).sum()),validation_loss=float(F.cross_entropy(torch.tensor(z),torch.tensor(y)))))
  assert state(model)==before and state(op,True)==buf_before
  print(json.dumps(dict(stage='validation',step=step,correct=int((z.argmax(1)==y).sum()),mAP=m['mAP'],mS2=m['mS2'],seconds=time.monotonic()-START)),flush=True);return z
 try:
  STAGE='initial_equivalence_and_evaluation';evaluate(0);initial_sha=checkpoint(0)
  save('initialization.json',dict(parameters=236097,original_state=before,operator_state=op_before,operator_buffers=buf_before,all79_zero_logits_exact=True,train_rows=1168,unique_train=610,class_rows=292,validation_records=79,BN_and_dropout_mode='eval; affine/new weights still trainable',gradient_precheck=p['gradient_precheck'],no_extra_preflight_updates=True))
  sampler=DataLoader(train.dataset,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(0),num_workers=0,drop_last=False);it=iter(sampler)
  opt=Optimizer([op],tp);assert {id(v) for g in opt.optim.param_groups for v in g['params']}=={id(v) for v in op.parameters()} and not {id(v) for v in model.parameters()}&{id(v) for g in opt.optim.param_groups for v in g['params']}
  first_effective=None;inner_after=None;trace=[]
  STAGE='train_new_CMSA_only'
  with (H/'training.jsonl').open('x',encoding='utf-8') as log:
   for step in range(1,148):
    try:ids,xs,y=next(it)
    except StopIteration:it=iter(sampler);ids,xs,y=next(it)
    assert set(ids)<=tids and not set(ids)&vids
    op.eval();opt.z_grad();rows,paths,first=engine.capture(train,ids,xs);r=engine.forward(rows,paths);terms=engine.loss(r,first,y.cuda(),tp);loss=terms['total'];assert torch.isfinite(loss) and loss.requires_grad
    loss.backward();grads={n:None if v.grad is None else float(v.grad.float().norm()) for n,v in op.named_parameters()}
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in op.parameters()) and all(v.grad is None for v in model.parameters())
    group_norm={group:sum(g*g for n,g in grads.items() if n.startswith(group+'.'))**0.5 for group in ['up','down','core']}
    if first_effective is None:assert group_norm['down']==group_norm['core']==0,'inner initial gradient unexpected before effective update'
    elif inner_after is None:
     assert group_norm['down']>0 and group_norm['core']>0,'first post-effective-update inner gradient absent';inner_after=step
     save('post_first_effective_update_gradients.json',dict(first_effective_update=first_effective,checked_before_update=step,group_norms=group_norm,gradients=grads,finite=True,original_gradients_none=True))
    lr=opt.get_lr();opt.g_step();UPDATES+=1;opt.update_lr()
    if first_effective is None and any(torch.count_nonzero(v).item()>0 for v in op.up.parameters()):first_effective=step
    assert all(torch.isfinite(v).all() for v in op.parameters()) and all(not m.training for m in op.modules())
    entry=dict(step=step,losses={n:float(v.detach()) for n,v in terms.items()},lr_before=lr,lr_after=opt.get_lr(),group_gradient_norms=group_norm,gradients=grads,record_ids=list(ids),labels=y.tolist(),candidate_counts=r['counts'],original_gradients_none=True)
    log.write(json.dumps(entry)+'\n');log.flush();trace.append(entry)
    if step in [1,2,3,49,98,147]:print(json.dumps(dict(stage=STAGE,step=step,total_loss=entry['losses']['total'],lr=lr,first_effective=first_effective,inner_gradient_step=inner_after,seconds=time.monotonic()-START)),flush=True)
    # Free each graph before the next batch, including retained head outputs.
    del terms,loss,r,rows,first
  assert UPDATES==147 and first_effective is not None and inner_after is not None
  op.zero_grad(set_to_none=True);STAGE='endpoint147_evaluation';final=evaluate(147);cp_sha=checkpoint(147,opt)
  assert state(model)==before and state(op)!=op_before and state(op,True)==buf_before and all(v.grad is None for v in model.parameters())
  assert all(sha(path)==s for path,s in READS.items())
  a,b=validation[0],validation[147];correct=int((final.argmax(1)==ref['labels']).sum())
  rules=dict(correct_ge71=correct>=71,mAP_gt_current_baseline=b['mAP']>a['mAP'],mS2_ge_baseline=b['mS2']>=a['mS2'],MacroF1_ge_baseline=b['F1']>=a['F1'],all_class_recalls_ge_baseline=all(v>=w for v,w in zip(b['recall'],a['recall'])))
  save('frozen_state_check.json',dict(before=before,after=state(model),all_original_parameters_buffers_unchanged=True,all_original_gradients_none=True,new_before=op_before,new_after=state(op),new_buffers_before=buf_before,new_buffers_after=state(op,True),new_BN_statistics_unchanged=True,all_modules_eval=True))
  save('completed.json',dict(state='completed',updates=UPDATES,seed=0,selected_step=147,validation_steps=[0,147],checkpoint=str(H/'cmsa_step0147.pt'),checkpoint_sha256=cp_sha,initial_checkpoint_sha256=initial_sha,correct=correct,initial_metrics=a,final_metrics=b,rules=rules,accepted=all(rules.values()),first_effective_update=first_effective,inner_nonzero_checked_before_update=inner_after,original_state_unchanged=True,new_buffers_unchanged=True,new_parameters_changed=True,no_Test=True,no_search=True,no_extension=True,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),inputs=READS,next='STOP_WAIT_USER_NO_AUTOMATIC_EXPERIMENT'))
  print('COMPLETED_CMSA_SINGLE_147_SCREEN',flush=True)
 finally:engine.close()

if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,updates=UPDATES,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-START,next='STOP_NO_RETRY'));raise
