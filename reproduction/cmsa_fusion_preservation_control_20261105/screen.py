"""Matched final-CE vs final-CE+KL,147 updates per arm. Original sources immutable."""
from pathlib import Path
import csv,hashlib,importlib.util,json,os,sys,time,traceback
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from adapter_runtime import IsolatedBottleneckCMSA
from cmsa_engine import ReplayEngine,exact
STAGE='source';UPDATES={'A_FINAL_CE':0,'B_CE_KL':0};START=time.monotonic();READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m,buffers=False):
 h=hashlib.sha256()
 for n,t in sorted(m.named_buffers() if buffers else m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def objective(z,teacher,y,weight):
 with torch.autocast('cuda',enabled=False):
  ce=F.cross_entropy(z.float(),y)
  # FP64 for small preservation differences; no temperature or class-specific weight.
  kl=F.kl_div(F.log_softmax(z.double(),1),F.log_softmax(teacher.detach().double(),1),reduction='batchmean',log_target=True)
  total=ce.double()+weight*kl
 return ce,kl,total
def grad_summary(loss,op,retain=True):
 named=list(op.named_parameters());gs=torch.autograd.grad(loss,[v for _,v in named],allow_unused=True,retain_graph=retain)
 assert all(g is not None and torch.isfinite(g).all() for g in gs)
 norms={n:float(g.float().norm()) for (n,_),g in zip(named,gs)}
 return gs,dict(norm=sum(v*v for v in norms.values())**.5,groups={k:sum(v*v for n,v in norms.items() if n.startswith(k+'.'))**.5 for k in ['up','down','core']},parameters=norms)
def main():
 global STAGE
 from reproduce import seed_all
 from data import build_dataloader
 from nets.optimizer import Optimizer
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),unix=time.time(),arms=list(UPDATES),max_updates_per_arm=147,validation_steps=[0,147]))
 p=read(H/'run_config.json');expected=read(H/'input_manifest.json')
 for path,want in expected.items():assert sha(path)==want,path;READS[path]=want
 for n,want in read(H/'payload_SHA256.json').items():assert sha(H/n)==want,n;READS[str(H/n)]=want
 assert p['arms']=={'A_FINAL_CE':0.,'B_CE_KL':1.} and p['max_updates_per_arm']==147
 old=read(p['initial_gradient_receipt']);assert old['initial_gradient_path_pass'] and old['training_updates']==0
 cfg=read(p['configuration']);q=read(p['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0;tp['inter_val']=147
 for k,v in p['optimizer'].items():assert tp[k]==v
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=10*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 mapping=read(cfg['paths']['mapping_path']);assert [mapping[k] for k in p['class_order']]==[0,1,2,3]
 tids={r for r,_ in train.dataset.lst};vids={r for r,_ in val.dataset.lst}
 assert len(tids)==610 and len(vids)==len(val.dataset)==79 and not tids&vids and len(train.dataset.lst)==1168
 assert Counter(label for _,label in train.dataset.lst)==Counter({k:292 for k in p['class_order']})
 STAGE='load_frozen_baseline'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt');model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 cp=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True);assert cp['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(cp['adapter_state'],strict=True)
 before=state(model);assert before==p['original_model_state']
 ops={a:IsolatedBottleneckCMSA().cuda().float().eval() for a in UPDATES}
 assert all(sum(v.numel() for v in op.parameters())==236097 for op in ops.values())
 initial=state(ops['A_FINAL_CE']);assert initial==p['expected_initial_operator_state'] and all(state(op)==initial for op in ops.values());buf=state(ops['A_FINAL_CE'],True)
 engine=ReplayEngine(model,ops['A_FINAL_CE']);torch.cuda.reset_peak_memory_stats()
 with np.load(p['reference_outputs'],allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
 assert [rid for rid,_ in val.dataset.lst]==ref['ids'].tolist()
 spec=importlib.util.spec_from_file_location('audited_metrics',p['metrics_source']);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
 def checkpoint(arm,step,opt=None):
  f=H/f'{arm}_step{step:04d}.pt';assert not f.exists();op=ops[arm]
  torch.save(dict(arm=arm,step=step,seed=0,cmsa_state={n:v.detach().cpu().clone() for n,v in op.state_dict().items()},original_model_state=before,base_checkpoint_sha256=q['base_checkpoint_sha256'],MSRA_checkpoint_sha256=q['current_adapter_reference']['sha256'],config_sha256=sha(H/'run_config.json'),optimizer_state=None if opt is None else opt.optim.state_dict()),f);return sha(f)
 validation={a:{} for a in UPDATES};probe_rows=[];initial_checks={}
 try:
  STAGE='TRAIN_only_zero_update_gradient_gate'
  chosen=[];seen=set()
  for cls in range(4):
   count=0
   for i,(rid,label) in enumerate(train.dataset.lst):
    if rid not in seen and mapping[label]==cls:
     chosen.append(i);seen.add(rid);count+=1
     if count==2:break
   assert count==2
  ids,xs,y=next(iter(DataLoader(Subset(train.dataset,chosen),batch_size=8,shuffle=False,num_workers=0)));assert set(ids)<=tids and not set(ids)&vids
  rows,paths,first=engine.capture(train,ids,xs);teacher=engine.teacher(rows,paths)
  for arm,op in ops.items():
   engine.op=op;r=engine.forward(rows,paths,strict_zero=True);exact(r['fusion_for_loss'],teacher,'teacher/student zero equivalence');ce,kl,total=objective(r['fusion_for_loss'],teacher,y.cuda(),p['arms'][arm])
   assert ce.requires_grad and kl.requires_grad and float(kl)==0 and not teacher.requires_grad
   _,gce=grad_summary(ce,op);_,gkl=grad_summary(kl,op)
   assert gce['norm']>0 and gce['groups']['down']==gce['groups']['core']==0
   # Initial zero KL has only FP64 roundoff-scale autograd residual, not a useful signal.
   assert gkl['norm']<=1e-9*max(1.,gce['norm'])
   initial_checks[arm]=dict(logits_exact=True,teacher_detached=True,CE=float(ce),KL=float(kl),CE_gradient=gce,KL_gradient=gkl,parameter_updates=0)
   assert state(op)==initial and state(op,True)==buf and all(v.grad is None for v in op.parameters())
   del r,ce,kl,total
  assert state(model)==before
  save('preflight_passed.json',dict(training_ids=list(ids),labels=y.tolist(),only_training_images=True,checks=initial_checks,original_state_unchanged=True,operator_states_unchanged=True,extra_updates=0))
  del rows,paths,first,teacher
  STAGE='initial_both_arms79_equivalence'
  def evaluate(arm,step):
   engine.op=ops[arm];engine.op.eval();outs=[];cfp=[];octs=[];routes=[];rids=[];ys=[];counts=[]
   with torch.inference_mode():
    for ids,xs,y in val:
     rr,pp,ff=engine.capture(val,ids,xs);out=engine.forward(rr,pp,strict_zero=(step==0))
     if step==0:exact(engine.teacher(rr,pp),out['median'],'native teacher zero output')
     outs.append(out['median'].float().cpu().numpy());cfp.append(out['CFP'].float().cpu().numpy());octs.append(out['OCT'].float().cpu().numpy());routes.append(out['route'].float().cpu().numpy());rids+=list(ids);ys+=y.tolist();counts+=out['counts']
   z=np.concatenate(outs);labels=np.array(ys);assert rids==ref['ids'].tolist() and np.array_equal(labels,ref['labels']) and np.array_equal(counts,ref['counts'])
   if step==0:assert np.array_equal(z,ref['median'])
   m=mm.evaluate(z,labels)['metrics']['softmax'];validation[arm][step]=m
   with (H/f'{arm}_validation_step{step:04d}.npz').open('xb') as f:np.savez_compressed(f,ids=np.array(rids),labels=labels,counts=np.array(counts),logits=z,CFP=np.concatenate(cfp),OCT=np.concatenate(octs),route=np.concatenate(routes))
   save(f'{arm}_validation_step{step:04d}.json',dict(step=step,arm=arm,correct=int((z.argmax(1)==labels).sum()),metrics=m,validation_loss=float(F.cross_entropy(torch.tensor(z),torch.tensor(labels)))))
   assert state(model)==before and state(engine.op,True)==buf
   print(json.dumps(dict(stage='validation',arm=arm,step=step,correct=int((z.argmax(1)==labels).sum()),mAP=m['mAP'],seconds=time.monotonic()-START)),flush=True);return z
  for arm in UPDATES:evaluate(arm,0);checkpoint(arm,0)
  optimizers={arm:Optimizer([op],tp) for arm,op in ops.items()}
  for arm,opt in optimizers.items():assert {id(v) for g in opt.optim.param_groups for v in g['params']}=={id(v) for v in ops[arm].parameters()}
  first_effective={a:None for a in UPDATES};inner_step={a:None for a in UPDATES}
  sampler=DataLoader(train.dataset,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(0),num_workers=0,drop_last=False);it=iter(sampler)
  STAGE='matched147_each_arm'
  with (H/'training.jsonl').open('x') as log:
   for step in range(1,148):
    try:ids,xs,y=next(it)
    except StopIteration:it=iter(sampler);ids,xs,y=next(it)
    assert set(ids)<=tids and not set(ids)&vids
    # One actual frozen capture and teacher shared verbatim by both arms.
    rows,paths,first=engine.capture(train,ids,xs);teacher=engine.teacher(rows,paths)
    inp=hashlib.sha256()
    for k in sorted(xs):inp.update(xs[k].contiguous().view(torch.uint8).numpy().tobytes())
    entry=dict(step=step,ids=list(ids),labels=y.tolist(),counts=list(map(len,paths)),input_sha256=inp.hexdigest(),teacher_sha256=hashlib.sha256(teacher.cpu().numpy().tobytes()).hexdigest(),arms={})
    for arm,op in ops.items():
     engine.op=op;op.eval();opt=optimizers[arm];opt.z_grad();out=engine.forward(rows,paths);ce,kl,loss=objective(out['fusion_for_loss'],teacher,y.cuda(),p['arms'][arm]);assert torch.isfinite(loss)
     if step in [1,3,49,98,147]:
      gc,sc=grad_summary(ce,op);gk,sk=grad_summary(kl,op);dot=aa=bb=0.;active=[]
      for (name,_),x,z in zip(op.named_parameters(),gc,gk):
       if float(x.norm())>0 and float(z.norm())>0:
        x=x.double();z=z.double();dot+=float((x*z).sum());aa+=float((x*x).sum());bb+=float((z*z).sum());active.append(name)
      cosine=dot/(aa*bb)**.5 if active and aa>0 and bb>0 else None
      probe_rows.append(dict(step=step,arm=arm,CE_gradient=sc,KL_gradient=sk,KL_CE_norm_ratio=sk['norm']/sc['norm'] if sc['norm'] else None,cosine=cosine,initial_roundoff_only=(step==1),shared_active=active))
      del gc,gk,x,z
     loss.backward();grads={n:None if v.grad is None else float(v.grad.float().norm()) for n,v in op.named_parameters()}
     assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in op.parameters()) and all(v.grad is None for v in model.parameters())
     gn={k:sum(v*v for n,v in grads.items() if n.startswith(k+'.'))**.5 for k in ['up','down','core']}
     if first_effective[arm] is None:assert gn['down']==gn['core']==0
     elif inner_step[arm] is None:
      assert gn['down']>0 and gn['core']>0;inner_step[arm]=step
     lr=opt.get_lr();opt.g_step();UPDATES[arm]+=1;opt.update_lr()
     if first_effective[arm] is None and any(torch.count_nonzero(v).item()>0 for v in op.up.parameters()):first_effective[arm]=step
     assert all(torch.isfinite(v).all() for v in op.parameters()) and all(not m.training for m in op.modules())
     entry['arms'][arm]=dict(CE=float(ce.detach()),KL=float(kl.detach()),loss=float(loss.detach()),KL_weight=p['arms'][arm],lr_before=lr,lr_after=opt.get_lr(),group_gradients=gn,gradients=grads,original_gradients_none=True)
     del out,ce,kl,loss
    log.write(json.dumps(entry)+'\n');log.flush()
    if step in [1,2,3,49,98,147]:print(json.dumps(dict(stage=STAGE,step=step,updates=UPDATES,losses={a:v['loss'] for a,v in entry['arms'].items()},inner_steps=inner_step,seconds=time.monotonic()-START)),flush=True)
    del rows,paths,first,teacher
  assert UPDATES=={'A_FINAL_CE':147,'B_CE_KL':147} and all(x is not None for x in inner_step.values())
  save('gradient_probes.json',probe_rows);STAGE='endpoint_evaluation';results={}
  for arm,op in ops.items():
   op.zero_grad(set_to_none=True);out=evaluate(arm,147);digest=checkpoint(arm,147,optimizers[arm]);a,b=validation[arm][0],validation[arm][147];correct=int((out.argmax(1)==ref['labels']).sum())
   rules=dict(correct_ge71=correct>=71,mAP_gt_baseline=b['mAP']>a['mAP'],mS2_ge_baseline=b['mS2']>=a['mS2'],MacroF1_ge_baseline=b['F1']>=a['F1'],all_class_recalls_ge_baseline=all(v>=w for v,w in zip(b['recall'],a['recall'])))
   assert state(op)!=initial and state(op,True)==buf
   results[arm]=dict(correct=correct,metrics=b,rules=rules,accepted=all(rules.values()),checkpoint=str(H/f'{arm}_step0147.pt'),checkpoint_sha256=digest,first_effective_update=first_effective[arm],inner_nonzero_before_update=inner_step[arm],new_state=state(op))
  assert state(model)==before and all(v.grad is None for v in model.parameters()) and all(sha(path)==s for path,s in READS.items())
  save('frozen_state_check.json',dict(original_before=before,original_after=state(model),all_original_parameters_buffers_equal=True,all_original_gradients_none=True,initial_new_state=initial,new_states={a:state(op) for a,op in ops.items()},initial_new_buffers=buf,final_new_buffers={a:state(op,True) for a,op in ops.items()},all_modules_eval=True))
  save('completed.json',dict(state='completed',updates=UPDATES,selected_step=147,validation_steps=[0,147],results=results,original_state_unchanged=True,new_BN_buffers_unchanged=True,matched_training_inputs=True,initial_CE_gradient_pass=True,initial_KL_zero_expected=True,weight_fixed=1.,no_Test=True,no_search=True,no_extra_updates=True,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),inputs=READS,next='STOP_WAIT_USER_NO_MORE_TRAINING'))
  print('COMPLETED_MATCHED_CE_KL_147_EACH',flush=True)
 finally:engine.close()
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save('failed.json',dict(state='failed',stage=STAGE,updates=UPDATES,type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-START,next='STOP_NO_RETRY'));raise
