"""Frozen NKM integration equivalence + TRAIN-only autograd; no optimizer."""
from pathlib import Path
import ast,csv,hashlib,json,os,sys,time,traceback
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from integration_helpers import controlled_readout,collect_bags,frozen_forward,apply_pool,gradient_probe
from nkm_pool import RepairedNKM
START=time.monotonic();STAGE='provenance';READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def save(name,x):
 with (HERE/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def read(p):
 READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def state_hash(items):
 import torch
 h=hashlib.sha256()
 for n,t in sorted(items):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def main():
 global STAGE
 import torch
 from reproduce import seed_all
 from data import build_dataloader
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),unix=time.time(),updates=0,scope='frozen integration + TRAIN autograd.grad only'))
 p=read(HERE/'resume_protocol.json');expected=read(HERE/'input_manifest.json')
 for path,h in expected.items():
  assert sha(path)==h,(path,'SHA mismatch');READS[path]=h
 for name in ['probe_integration.py','integration_helpers.py','nkm_pool.py','resume_protocol.json','baseline_reference.npz']:READS[str(HERE/name)]=sha(HERE/name)
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
 assert torch.cuda.mem_get_info()[0]>=5*1024**3,'GPU busy; do not interrupt other jobs'
 os.chdir(ROOT);torch.set_num_threads(4);seed_all(0);torch.set_grad_enabled(True)
 cfg=read(p['configuration_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert tp['batch_size']==8 and tp['img_size']==448
 assert Path(tp['dinov2_b_ckpt']).is_file();os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 vi={r[0] for r in val.dataset.lst};ti={r[0] for r in train.dataset.lst}
 assert len(val.dataset)==len(vi)==79 and len(ti)==610 and not vi&ti
 with np.load(HERE/'baseline_reference.npz',allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
 assert [r[0] for r in val.dataset.lst]==ref['ids'].tolist()
 STAGE='load_frozen_current_model'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 assert state_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))==p['base_state_sha256']
 cp=p['current_adapter_reference'];bundle=torch.load(cp['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 assert state_hash(model.smsa_adapters.state_dict().items())==cp['state_sha256']
 model.eval();model.requires_grad_(False);before=state_hash(model.state_dict().items())
 assert all(not m.training for m in model.modules()) and all(v.grad is None for v in model.parameters())
 cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all()
 pool=RepairedNKM(**dict(input_dim=768,num_blocks=2,hidden_dim=128,seed=0)).cuda().float()
 assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
 assert sum(v.numel() for v in pool.parameters())==395264
 pool_before=state_hash(pool.state_dict().items());torch.cuda.reset_peak_memory_stats()
 STAGE='all79_initialization_equivalence'
 ids_all=[];ys=[];counts=[];single=[];mean=[];nkm=[];flat=[];offsets=[0];batch_receipts=[]
 with controlled_readout(model) as ctx:
  for ids,xs,y in val:
   x={k:v.float().contiguous().cuda() for k,v in xs.items()}
   a,b,bags,c0,prompts=collect_bags(model,val,ids,x,ctx)
   with torch.no_grad():pooled=apply_pool(pool,bags)
   assert torch.equal(pooled,torch.stack([bag.mean(0) for bag in bags]))
   c,cls,pr=frozen_forward(model,x,ctx,pooled=pooled)
   assert torch.equal(c[0],b[0]) and torch.equal(cls['0'],c0['0'])
   assert all(torch.equal(pr[k],v) for k,v in prompts.items())
   assert all(torch.equal(c[2][m],b[2][m]) for m in [0,1]) and torch.equal(c[3],b[3])
   for i,bag in enumerate(bags):
    if len(bag)==1:assert torch.equal(c[0][i],a[0][i])
    flat.extend(bag.float().cpu().numpy());offsets.append(len(flat))
   ids_all+=list(ids);ys+=y.tolist();counts+=list(map(len,bags))
   for dst,result in [(single,a),(mean,b),(nkm,c)]:dst.append(result[0].float().cpu().numpy())
   batch_receipts.append(dict(batch=len(batch_receipts),records=len(ids),mean_CLS_exact=True,final_logits_exact=True,CFP_INT_and_route_exact=True))
   print(json.dumps(dict(stage=STAGE,records=len(ids_all),seconds=round(time.monotonic()-START,2))),flush=True)
  arrays=dict(ids=np.array(ids_all),labels=np.array(ys),counts=np.array(counts),single=np.concatenate(single),mean=np.concatenate(mean),nkm=np.concatenate(nkm))
  assert all(np.array_equal(arrays[k],ref[k]) for k in ['ids','labels','counts','single','mean'])
  assert np.array_equal(arrays['nkm'],ref['mean'])
  np.savez_compressed(HERE/'initialization_outputs.npz',**arrays)
  np.savez_compressed(HERE/'current_val_CLS.npz',ids=arrays['ids'],labels=arrays['labels'],candidate_counts=arrays['counts'],offsets=np.array(offsets),features=np.asarray(flat,dtype=np.float32))
  save('initialization_equivalence.json',dict(all79_current_single_and_mean_exact=True,nkm_mean_logits_max_abs=0,parameters=395264,single_records=int((arrays['counts']==1).sum()),multi_records=int((arrays['counts']>1).sum()),batches=batch_receipts,checkpoint=cp,mode='Original frozen backbone BF16/SDPA; NKM FP32; no new classification-gain claim'))
  STAGE='train_only_loss_gradient'
  selected=None
  for ids,xs,y in train:
   assert set(ids)<=ti and not set(ids)&vi
   if any(len(rid.split(',')[1].split())>1 for rid in ids):selected=(ids,xs,y);break
  assert selected is not None
  ids,xs,y=selected;x={k:v.float().contiguous().cuda() for k,v in xs.items()}
  a,b,bags,c0,prompts=collect_bags(model,train,ids,x,ctx)
  rows=gradient_probe(model,pool,x,bags,y.cuda(),ctx,tp)
  with (HERE/'loss_gradient_statistics.csv').open('x',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  assert all(not r['norm'] for r in rows if '.layers.0.' in r['parameter'])
  assert any(r['norm'] and r['norm']>0 for r in rows if r['loss']=='configured_total')
  save('train_gradient_receipt.json',dict(record_ids=list(ids),all_train_not_val=True,preprocessing='Official deterministic eval preprocessing on real TRAIN records; no augmentation test',candidate_counts=list(map(len,bags)),initial_hidden_zero_expected=True,total_and_OCT_aux_gradient_nonzero=True,fusion_CE_gradient_blocked_by_original_detach=True,all_model_and_pool_dot_grad_none=True,updates=0))
 STAGE='immutability'
 assert state_hash(model.state_dict().items())==before and state_hash(pool.state_dict().items())==pool_before
 assert all(not m.training for m in model.modules()) and all(v.grad is None for v in model.parameters()) and all(v.grad is None for v in pool.parameters())
 assert all(sha(path)==h for path,h in READS.items())
 save('input_hashes.json',READS)
 save('completed.json',dict(state='completed',training_updates=0,optimizer_created=False,no_test=True,EI_model_state_unchanged=True,NKM_state_unchanged=True,full_model_state_sha256=before,pool_state_sha256=pool_before,all79_equivalence=True,train_gradient_checked=True,device=torch.cuda.get_device_name(0),elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),next='Stop; no training is authorized by this probe'))
 print('COMPLETED_ZERO_TRAIN_INTEGRATION',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,error_type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START,training_updates=0));raise
