"""One fixed 147-update NKM screen; frozen EI; no Test or search."""
from pathlib import Path
import csv,hashlib,importlib.util,json,os,sys,time,traceback
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from nkm_pool import RepairedNKM
from integration_helpers import controlled_readout,collect_bags,frozen_forward,apply_pool
STAGE='source_checks';UPDATES=0;START=time.monotonic();READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def save(n,x):
 with (HERE/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def state_hash(items):
 h=hashlib.sha256()
 for n,t in sorted(items):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def main():
 global STAGE,UPDATES
 from reproduce import seed_all
 from data import build_dataloader
 from nets.optimizer import Optimizer
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 p=read(HERE/'run_config.json');expected=read(HERE/'input_manifest.json')
 save('started.json',dict(pid=os.getpid(),unix=time.time(),max_updates=147,seed=0,validation_steps=[0,147]))
 assert p['max_updates']==147 and p['validation_steps']==[0,147]
 for path,h in expected.items():assert sha(path)==h,path;READS[path]=h
 for n in ['screen.py','nkm_pool.py','integration_helpers.py','run_config.json']:READS[str(HERE/n)]=sha(HERE/n)
 pre=Path(p['preflight']);q=read(pre/'resume_protocol.json');done=read(pre/'completed.json')
 assert done['state']=='completed' and done['all79_equivalence'] and done['train_gradient_checked']
 cfg=read(q['configuration_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0;tp['inter_val']=147
 for k,v in p['optimizer'].items():assert tp[k]==v,(k,tp[k],v)
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_bf16_supported()
 assert torch.cuda.mem_get_info()[0]>=5*1024**3,'GPU is busy; no other job may be stopped'
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 mapping=read(cfg['paths']['mapping_path']);assert [mapping[k] for k in p['class_order']]==[0,1,2,3]
 balanced=list(train.dataset.lst);unique={rid:label for rid,label in balanced}
 assert len(balanced)==1168 and len(unique)==610 and len(val.dataset)==79
 assert Counter(mapping[y] for _,y in balanced)==Counter({0:292,1:292,2:292,3:292})
 assert not set(unique)&{x[0] for x in val.dataset.lst}
 train.dataset.lst=list(unique.items())
 STAGE='load_current_frozen_EI'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state_hash(model.state_dict().items());assert before==done['full_model_state_sha256']
 pool=RepairedNKM(input_dim=768,num_blocks=2,hidden_dim=128,seed=0).cuda().float()
 assert sum(v.numel() for v in pool.parameters())==395264
 pool_before=state_hash(pool.state_dict().items());torch.cuda.reset_peak_memory_stats()
 with np.load(pre/'initialization_outputs.npz',allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
 with np.load(pre/'current_val_CLS.npz',allow_pickle=False) as z:valfeatures={k:z[k].copy() for k in z.files}
 assert np.array_equal(valfeatures['ids'],ref['ids']) and [x[0] for x in val.dataset.lst]==ref['ids'].tolist()
 data={'val':valfeatures}
 STAGE='extract_current_train_CLS'
 with controlled_readout(model) as ctx:
  ids_all=[];ys=[];counts=[];features=[];offsets=[0]
  for ids,xs,y in train:
   x={k:v.float().contiguous().cuda() for k,v in xs.items()}
   _,_,bags,_,_=collect_bags(model,train,ids,x,ctx)
   for b in bags:features.extend(b.float().cpu().numpy());offsets.append(len(features))
   ids_all+=list(ids);ys+=y.tolist();counts+=list(map(len,bags))
   if len(ids_all)%80==0 or len(ids_all)==610:print(json.dumps(dict(stage=STAGE,records=len(ids_all),seconds=round(time.monotonic()-START,1))),flush=True)
  data['train']=dict(ids=np.array(ids_all),labels=np.array(ys),candidate_counts=np.array(counts),offsets=np.array(offsets),features=np.asarray(features,dtype=np.float32))
  np.savez_compressed(HERE/'current_train_CLS.npz',**data['train'])
  idx={str(r):i for i,r in enumerate(ids_all)};rows=[idx[rid] for rid,_ in balanced]
  assert all(int(data['train']['labels'][idx[rid]])==mapping[label] for rid,label in balanced)
  for z in data.values():
   assert np.array_equal(np.diff(z['offsets']),z['candidate_counts']) and np.isfinite(z['features']).all()
   z['gpu']=torch.from_numpy(z['features']).float().cuda()
  def bag(split,i):
   z=data[split];a,b=map(int,z['offsets'][i:i+2]);return z['gpu'][a:b]
  with torch.no_grad():
   for split in ['train','val']:
    for i in range(len(data[split]['ids'])):
     b=bag(split,i);v=pool(b[None])[0];assert torch.equal(v,b.mean(0))
  spec=importlib.util.spec_from_file_location('audited_metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
  validation={};control={}
  def evaluate(step):
   pool.eval();out=[];labels=[];rids=[];pos=0
   for bi,(ids,xs,y) in enumerate(val):
    x={k:v.float().contiguous().cuda() for k,v in xs.items()}
    with torch.no_grad():pooled=apply_pool(pool,[bag('val',i) for i in range(pos,pos+len(ids))])
    r,cls,prompts=frozen_forward(model,x,ctx,pooled=pooled)
    if step==0:control[bi]=(cls['0'].clone(),{k:v.clone() for k,v in prompts.items()})
    else:
     assert torch.equal(cls['0'],control[bi][0]) and all(torch.equal(v,control[bi][1][k]) for k,v in prompts.items())
    out.append(r[0].float().cpu().numpy());labels+=y.tolist();rids+=list(ids);pos+=len(ids)
   z=np.concatenate(out);y=np.array(labels);assert np.array_equal(np.array(rids),ref['ids']) and np.array_equal(y,ref['labels'])
   if step==0:assert np.array_equal(z,ref['mean'])
   singleton=ref['counts']==1;assert np.array_equal(z[singleton],ref['single'][singleton])
   m=mm.evaluate(z,y)['metrics']['softmax'];validation[step]=m
   np.savez_compressed(HERE/f'validation_step{step:04d}.npz',ids=np.array(rids),labels=y,scores=z)
   save(f'validation_step{step:04d}.json',dict(step=step,metrics=m,correct=int((z.argmax(1)==y).sum()),validation_loss=float(F.cross_entropy(torch.tensor(z),torch.tensor(y)))))
   print(json.dumps(dict(validation_step=step,metrics=m)),flush=True);return z
  STAGE='initialization_equivalence';evaluate(0)
  assert state_hash(model.state_dict().items())==before and all(v.grad is None for v in model.parameters())
  def checkpoint(step):
   f=HERE/f'nkm_step{step:04d}.pt';assert not f.exists()
   torch.save(dict(step=step,seed=0,pool_state={n:v.detach().cpu() for n,v in pool.state_dict().items()},config_sha256=sha(HERE/'run_config.json'),EI_state_sha256=before,adapter_checkpoint_sha256=q['current_adapter_reference']['sha256']),f);return sha(f)
  initial_sha=checkpoint(0);save('preflight_passed.json',dict(current_train_records=610,current_train_CLS=len(features),parameters=395264,initial_all_train_val_means_exact=True,all79_logits_equal_mean=True,EI_unchanged=True,gradient_preflight=str(pre/'train_gradient_receipt.json'),additional_preflight_updates=0))
  sampler=DataLoader(rows,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(0),num_workers=0,drop_last=False);it=iter(sampler)
  opt=Optimizer([pool],tp);assert {id(v) for group in opt.optim.param_groups for v in group['params']}=={id(v) for v in pool.parameters()}
  STAGE='train_NKM_only';hidden_active=None;first_change=None
  with (HERE/'training.jsonl').open('x') as log:
   for step in range(1,148):
    try:ix=next(it)
    except StopIteration:it=iter(sampler);ix=next(it)
    pool.train();opt.z_grad();pooled=apply_pool(pool,[bag('train',int(i)) for i in ix]);y=torch.tensor([int(data['train']['labels'][int(i)]) for i in ix],device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=F.cross_entropy(model.second_backbones['1'].fc(pooled),y)
    assert torch.isfinite(loss)
    if loss.requires_grad:loss.backward()
    gradients={n:None if v.grad is None else float(v.grad.float().norm()) for n,v in pool.named_parameters()}
    assert all(v.grad is None or torch.isfinite(v.grad).all() for v in pool.parameters()) and all(v.grad is None for v in model.parameters())
    if hidden_active is None and any(g is not None and g>0 for n,g in gradients.items() if '.layers.0.weight' in n):hidden_active=step
    lr=opt.get_lr();opt.g_step();UPDATES+=1;opt.update_lr()
    if first_change is None and any(torch.count_nonzero(v).item()>0 for n,v in pool.named_parameters() if '.layers.2.weight' in n):first_change=step
    assert all(torch.isfinite(v).all() for v in pool.parameters())
    log.write(json.dumps(dict(step=step,loss=float(loss.detach()),lr_before=lr,lr_after=opt.get_lr(),gradients=gradients,indices=list(map(int,ix)),record_ids=[str(data['train']['ids'][int(i)]) for i in ix],original_gradients_none=True))+'\n');log.flush()
    if step%49==0:print(json.dumps(dict(train_step=step,loss=float(loss.detach()),hidden_active=hidden_active)),flush=True)
  assert UPDATES==147 and hidden_active is not None and first_change is not None
  pool.zero_grad(set_to_none=True);STAGE='endpoint_evaluation';final=evaluate(147);cp_sha=checkpoint(147)
  assert before==state_hash(model.state_dict().items()) and state_hash(pool.state_dict().items())!=pool_before
  assert all(not m.training for m in model.modules()) and all(v.grad is None for v in model.parameters())
  assert all(sha(f)==h for f,h in READS.items())
  b,m=validation[0],validation[147];correct=int((final.argmax(1)==ref['labels']).sum())
  rules=dict(mAP_gt_mean=m['mAP']>b['mAP'],correct_ge69=correct>=69,mS2_ge_mean=m['mS2']>=b['mS2'],dry_recall_ge80=m['recall'][1]>=.8,pcv_recall_ge85=m['recall'][2]>=.85)
  save('frozen_state_check.json',dict(before=before,after=state_hash(model.state_dict().items()),all_original_parameters_and_buffers_equal=True,all_original_gradients_none=True,all_original_modules_eval=True))
  save('input_hashes.json',READS)
  save('completed.json',dict(state='completed',updates=UPDATES,validation_steps=[0,147],selected_step=147,checkpoint_sha256=cp_sha,initial_checkpoint_sha256=initial_sha,accepted=all(rules.values()),rules=rules,correct=correct,mean_metrics=b,final_metrics=m,first_effective_update=first_change,hidden_gradient_nonzero_step=hidden_active,EI_unchanged=True,no_Test=True,no_search=True,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),next='STOP; no extension or automatic experiment'))
  print('COMPLETED_FIXED_147_UPDATES',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,updates=UPDATES,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START));raise
