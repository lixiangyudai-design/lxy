"""Frozen paired-feature preparation and TRAIN-only gradient probe. No optimizer."""
from pathlib import Path
import csv,hashlib,json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F
from integration_helpers import controlled_readout,frozen_forward
from bimodal_lmf import BimodalLMF,comparison_mlp
START=time.monotonic();STAGE='provenance';READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def state(items):
 h=hashlib.sha256()
 for n,t in sorted(items):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 global STAGE
 from collections import Counter
 from reproduce import seed_all
 from data import build_dataloader
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),unix=time.time(),optimizer_instances=0,parameter_updates=0))
 p=read(H/'protocol.json');expected=read(H/'input_manifest.json')
 for path,digest in expected.items():assert sha(path)==digest,path;READS[path]=digest
 for n in ['probe.py','bimodal_lmf.py','integration_helpers.py','pre_execution_review.json']:READS[str(H/n)]=sha(H/n)
 q=read(p['resume_reference']);cfg=read(p['configuration_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert tp['batch_size']==8 and tp['img_size']==448 and os.environ.get('EI_USE_SDPA')=='1'
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=5*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 loaders={s:build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],name,cfg['paths']['mapping_path'],False) for s,name in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]}
 mapping=read(cfg['paths']['mapping_path']);assert [mapping[c] for c in p['class_order']]==[0,1,2,3]
 balanced=list(loaders['train'].dataset.lst);unique=dict(balanced);loaders['train'].dataset.lst=list(unique.items())
 assert len(balanced)==1168 and len(unique)==610 and len(loaders['val'].dataset)==79
 assert Counter(mapping[y] for _,y in balanced)==Counter({0:292,1:292,2:292,3:292})
 assert not set(unique)&{rid for rid,_ in loaders['val'].dataset.lst}
 caches={'train':arr(p['train_OCT_reference']),'val':arr(p['val_OCT_reference'])}
 ref=arr(p['validation_reference']);components=arr(p['components_reference'])
 prior=read(Path(p['train_OCT_reference']).parent/'completed.json');assert prior['state']=='completed' and prior['EI_unchanged']
 assert all(np.array_equal(components[k],ref[k]) for k in ['ids','labels','counts','single'])
 assert np.array_equal(components['fused'],ref['mean'])
 STAGE='load_frozen_current_EI'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state(model.state_dict().items());assert before==p['model_state']
 torch.cuda.reset_peak_memory_stats();outputs={};paired={};checks=[];train_batch=None
 with controlled_readout(model) as ctx:
  for split,loader in loaders.items():
   STAGE='extract_TRAIN_CFP_reuse_OCT' if split=='train' else 'exact79_baseline_reproduction'
   z=caches[split];assert [rid for rid,_ in loader.dataset.lst]==z['ids'].tolist()
   assert np.array_equal(np.diff(z['offsets']),z['candidate_counts']) and z['offsets'][-1]==len(z['features'])
   assert len(set(z['ids']))==len(z['ids']) and np.isfinite(z['features']).all()
   flat=torch.from_numpy(z['features']).float().cuda();fs=[];om=[];singles=[];means=[];pos=0
   for ids,xs,y in loader:
    x={k:v.float().contiguous().cuda() for k,v in xs.items()};a,cls,prompts=frozen_forward(model,x,ctx)
    assert list(ids)==z['ids'][pos:pos+len(ids)].tolist() and np.array_equal(y.numpy(),z['labels'][pos:pos+len(ids)])
    bags=[flat[int(z['offsets'][i]):int(z['offsets'][i+1])] for i in range(pos,pos+len(ids))]
    assert [len(rid.split(',')[1].split()) for rid in ids]==list(map(len,bags))
    assert torch.equal(cls['1'],torch.stack([b[0] for b in bags])),'Original first OCT CLS differs from cache'
    pooled=torch.stack([b.mean(0) for b in bags]);f=cls['0'].float().detach().clone()
    if split=='val':
     b,c,pr=frozen_forward(model,x,ctx,pooled=pooled)
     assert torch.equal(c['0'],f) and torch.equal(c['1'],pooled)
     assert all(torch.equal(pr[k],v) for k,v in prompts.items())
     assert torch.equal(a[2][0],b[2][0])
     assert all(torch.equal(a[1][m],b[1][m]) for m in [0,1])
     assert torch.equal(ctx['route_input'],torch.cat([f,pooled],1))
     singles.append(a[0].float().cpu().numpy());means.append(b[0].float().cpu().numpy())
    fs.append(f.cpu().numpy());om.append(pooled.cpu().numpy())
    if split=='train' and train_batch is None:train_batch=(f.clone(),pooled.clone(),y.cuda().clone(),list(ids))
    pos+=len(ids)
    if pos%80==0 or pos==len(z['ids']):print(json.dumps(dict(stage=STAGE,records=pos,seconds=round(time.monotonic()-START,2))),flush=True)
   f=np.concatenate(fs);o=np.concatenate(om);assert f.shape==o.shape==(len(z['ids']),768)
   assert np.isfinite(f).all() and np.isfinite(o).all()
   if split=='val':
    singles=np.concatenate(singles);means=np.concatenate(means)
    assert np.array_equal(singles,ref['single']) and np.array_equal(means,ref['mean'])
    assert np.array_equal(f,components['cls_0']) and np.array_equal(o,components['cls_1'])
    np.savez_compressed(H/'baseline_reproduction.npz',ids=z['ids'],labels=z['labels'],single=singles,mean=means)
   path=H/f'paired_{split}_CLS.npz';assert not path.exists()
   paired[split]=dict(ids=z['ids'],labels=z['labels'],candidate_counts=z['candidate_counts'],cfp=f,oct_mean=o)
   np.savez_compressed(path,**paired[split])
   checks.append(dict(split=split,records=pos,paired_shapes=[list(f.shape),list(o.shape)],all_first_OCT_exact=True,ids_labels_exact=True,feature_SHA256=sha(path)))
 # New heads consume the verified detached features directly, separate from the original detached fusion scores.
 STAGE='TRAIN_only_new_head_gradient_probe'
 cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all()
 lmf=BimodalLMF(seed=0).cuda().float()
 with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
  torch.manual_seed(0);mlp=comparison_mlp().cuda().float()
 assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
 heads={'LMF':lmf,'MLP':mlp};rows=[];headchecks=[]
 f,o,y,ids=train_batch;f=f.detach().clone();o=o.detach().clone()
 for name,head in heads.items():
  initial=state(head.state_dict().items());count=sum(v.numel() for v in head.parameters());assert count==p[name+'_parameters']
  for use_bf16 in [False,True]:
   for n in [1,8]:
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=use_bf16):
     output=head(f[:n],o[:n]) if name=='LMF' else head(torch.cat([f[:n],o[:n]],1))
     loss=F.cross_entropy(output,y[:n])
    assert output.shape==(n,4) and torch.isfinite(output).all() and torch.isfinite(loss)
    gradients=torch.autograd.grad(loss,list(head.parameters()),allow_unused=False)
    assert all(torch.isfinite(g).all() and g.float().norm()>0 for g in gradients)
    for (key,param),g in zip(head.named_parameters(),gradients):rows.append(dict(head=name,autocast_BF16=use_bf16,batch=n,parameter=key,gradient_norm=float(g.float().norm()),loss=float(loss.detach()),output_dtype=str(output.dtype),finite=True))
  assert state(head.state_dict().items())==initial and all(v.grad is None for v in head.parameters())
  headchecks.append(dict(head=name,parameters=count,before=initial,after=state(head.state_dict().items()),FP32_and_BF16_autocast_finite_nonzero_gradients=True))
 table('TRAIN_gradient_statistics.csv',rows)
 save('gradient_receipt.json',dict(record_ids=ids,all_train_not_val=True,autograd_only=True,optimizer_instances=0,updates=0,heads=headchecks,new_head_validation_metrics=False))
 STAGE='immutability'
 after=state(model.state_dict().items());assert after==before
 assert all(not m.training for m in model.modules()) and all(v.grad is None for v in model.parameters())
 assert all(sha(path)==digest for path,digest in READS.items())
 save('input_hashes.json',READS)
 save('frozen_state_check.json',dict(before=before,after=after,all_original_parameters_and_buffers_unchanged=True,all_original_gradients_None=True,all_original_modules_eval=True,head_states_unchanged=True))
 save('feature_provenance.json',dict(checks=checks,model_state_sha256=before,base_checkpoint_sha256=q['base_checkpoint_sha256'],adapter_sha256=q['current_adapter_reference']['sha256'],class_order=p['class_order'],TRAIN_source='CURRENT TASK FITTED model; NOT OOF',preprocessing=p['train_preprocessing'],train_unique_class_counts=dict(Counter(map(int,paired['train']['labels']))),balanced_rows=1168,train_val_record_ID_overlap=0,patient_independence='UNKNOWN',no_Test=True))
 save('completed.json',dict(state='completed',records_train=610,records_val=79,baseline79_single_and_mean_exact=True,paired_validation_CFP_OCT_exact=True,train_first_OCT_features_all_exact=True,LMF_parameters=24616,MLP_parameters=24660,FP32_BF16_autocast_gradient_pass=True,original_state_unchanged=True,optimizer_instances=0,training_updates=0,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch_version=torch.__version__,device=torch.cuda.get_device_name(0),completed_unix=time.time(),next='STOP; no formal training or efficacy claim'))
 print('COMPLETED_ZERO_UPDATE_LMF_INTERFACE',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,automatic_retry=False));raise
