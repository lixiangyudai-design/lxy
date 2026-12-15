"""One fixed stage1 OCT first->second sensitivity test, full original EI forward.
No training/optimizer/backward, no Test, no original source modification.
B pooling uses B's freshly recomputed candidate CLS only, never A's cached CLS.
"""
from pathlib import Path
import copy,hashlib,json,os,resource,sys,time,traceback
import numpy as np
TASK=Path(__file__).resolve().parents[1];ROOT=TASK.parents[1];OUT=TASK/'_run'
Z=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025';SRC=Z/'layout_consistent_run'
sys.path.insert(0,str(ROOT));START=time.monotonic();STAGE='input_checks';DONE=0
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,d):
 with (OUT/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def main():
 global STAGE,DONE
 save('started.json',dict(pid=os.getpid(),time_unix=time.time(),kind='finite_frozen_stage1_context',optimizer_created=False,updates=0))
 import torch
 from data import build_dataloader
 from data.dataset import read_rgb_image
 from nets import build_model
 from reproduce import seed_all
 from reproduction.ccf_residual_20261021 import load_msra_baseline
 from reproduction.shared_gate_control_20261019 import tensor_hash
 torch.set_num_threads(4);torch.set_grad_enabled(False);seed_all(0)
 assert os.environ.get('EI_USE_SDPA')=='1'
 protocol=read(TASK/'counterfactual_protocol.json');assert protocol['source_gate_passed'] and protocol['training_updates']==0 and protocol['no_extra_conditions']
 expected=protocol['input_SHA256']
 assert all(sha(ROOT/rel)==h for rel,h in expected.items())
 cache=dict(np.load(SRC/'val_per_OCT_CLS.npz',allow_pickle=False));records=[r for r in read(Z/'authorized_records.json') if r['split']=='val']
 assert len(records)==len(cache['ids'])==79 and cache['features'].shape==(134,768)
 assert cache['ids'].tolist()==[r['record_id'] for r in records]
 assert cache['labels'].tolist()==[protocol['class_order'].index(r['label']) for r in records]
 assert np.array_equal(np.diff(cache['offsets']),cache['candidate_counts'])
 paths=[sorted(r['OCT_paths']) for r in records]
 assert [len(p) for p in paths]==cache['candidate_counts'].tolist()
 cfg=read(ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json');tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
 assert tp['batch_size']==8 and tp['img_size']==448
 loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 assert [r[0] for r in loader.dataset.lst]==cache['ids'].tolist()
 ref=read(ROOT/'reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json')
 assert ref['checkpoint_sha256']==protocol['checkpoint_SHA256'] and sha(ref['checkpoint'])==protocol['checkpoint_SHA256']
 STAGE='load_frozen_model'
 model=load_msra_baseline(build_model(tp['net'],tp,False,'mmc',0).model,ref).cuda().eval()
 assert model._smsa_enabled and model.proj_dim==768
 assert all(not p.requires_grad and p.grad is None for p in model.parameters()) and not any(m.training for m in model.modules())
 before=tensor_hash(model.state_dict().items());assert before==protocol['state_SHA256']
 assert len(model.state_dict())==1522
 ctx=dict(anchor=None,override=None,first={},cls={},prompts={},fc={},route_input=None,anchor_applied=False);handles=[]
 def anchor_hook(module,args):
  if ctx['anchor'] is not None:
   assert len(args)==1 and set(args[0])=={1} and ctx['anchor'].shape==args[0][1].shape
   ctx['anchor_applied']=True;return ({1:ctx['anchor']},)
 handles.append(model.first_backbones['1'].register_forward_pre_hook(anchor_hook))
 for k in ('0','1'):
  def first_hook(module,args,result,k=k):
   assert isinstance(result,tuple) and len(result)==2
   ctx['first'][k]=result[1][:,0].detach().clone()
  handles.append(model.first_backbones[k].register_forward_hook(first_hook))
  def norm_hook(module,args,out,k=k):
   assert out.ndim==3 and out.shape[-1]==768
   if k=='1' and ctx['override'] is not None:
    out=out.clone();out[:,0]=ctx['override'].to(out.dtype)
   ctx['cls'][k]=out[:,0].detach().clone();return out
  handles.append(model.second_backbones[k].backbone.norm.register_forward_hook(norm_hook))
  def fc_hook(module,args,k=k):ctx['fc'][k]=args[0].detach().clone()
  handles.append(model.second_backbones[k].fc.register_forward_pre_hook(fc_hook))
 for key in model.projs_cls:
  def ph(module,args,result,key=key):ctx['prompts'][key]=result.detach().clone()
  handles.append(model.projs_cls[key].register_forward_hook(ph))
 def rh(module,args):ctx['route_input']=args[0].detach().clone()
 handles.append(model.route.register_forward_pre_hook(rh))
 calls=0
 def forward(xs,anchor=None,override=None):
  nonlocal calls
  for k in ('first','cls','prompts','fc'):ctx[k].clear()
  ctx['anchor']=anchor;ctx['override']=override;ctx['anchor_applied']=False
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):result=model(xs)
  calls+=1
  assert all(torch.equal(ctx['fc'][k],ctx['cls'][k]) for k in ('0','1'))
  assert torch.equal(ctx['route_input'],torch.cat([ctx['cls'][k] for k in model.modality_names],1))
  assert ctx['anchor_applied']==(anchor is not None)
  cap={f'first_cls_{k}':v.clone() for k,v in ctx['first'].items()}
  cap.update({f'INT_{k}':v[:,0].clone() for k,v in ctx['prompts'].items()})
  cap.update({f'stage2_cls_{k}':v.clone() for k,v in ctx['cls'].items()})
  cap.update({f'first_scores_{k}':result[1][int(k)].clone() for k in ('0','1')})
  cap.update({f'second_scores_{k}':result[2][int(k)].clone() for k in ('0','1')})
  cap['logits']=result[0].clone();cap['route']=result[3].clone()
  return cap
 def cpu(cap):return {k:v.float().cpu().numpy() for k,v in cap.items()}
 def fixed_B(a,b):
  # All candidates in B share the same stage1 context and CFP branch.
  for name in ['first_cls_0','first_cls_1','INT_0_1','INT_1_0','stage2_cls_0','first_scores_0','first_scores_1','second_scores_0']:
   assert torch.equal(a[name],b[name]),f'B context changed across stage2 candidates: {name}'
 STAGE='baseline_A_all79_exact_gate';astart=time.monotonic()
 flat=torch.from_numpy(cache['features']).float().contiguous().cuda();batches=[];aoutputs={};position=0
 for ids,xs,labels in loader:
  n=len(ids);indices=list(range(position,position+n));xcpu={k:v.float().contiguous() for k,v in xs.items()};x={k:v.cuda() for k,v in xcpu.items()}
  assert list(ids)==cache['ids'][indices].tolist() and np.array_equal(labels.numpy(),cache['labels'][indices])
  pooled=torch.stack([flat[int(cache['offsets'][i]):int(cache['offsets'][i+1])].mean(0) for i in indices])
  cap=forward(x,override=pooled);out=cpu(cap)
  assert np.array_equal(out['logits'],cache['mean_logits'][indices]),'STOP: A failed bitwise authoritative mean reproduction'
  for name,value in out.items():aoutputs.setdefault(name,[]).append(value)
  batches.append((indices,xcpu));position+=n
 assert position==79
 aoutputs={k:np.concatenate(v) for k,v in aoutputs.items()};boutputs={k:v.copy() for k,v in aoutputs.items()}
 save('baseline_gate.json',dict(passed=True,records=79,IDs_labels_aligned=True,logits_bitwise_equal=True,max_abs_logits_difference=0.,all_modules_eval=True,no_grad_enabled=not torch.is_grad_enabled(),parameters_and_buffers_state_SHA256=before,seconds=time.monotonic()-astart))
 np.savez_compressed(OUT/'A_baseline_outputs.npz',ids=cache['ids'],labels=cache['labels'],**aoutputs)
 print(json.dumps(dict(stage='A_exact_pass',cases=79,seconds=time.monotonic()-START)),flush=True)
 STAGE='fixed_B_first_to_second_context';bstart=time.monotonic();perview_max=np.zeros(79);controls=[];actual_reads=[];candidate_forwards=0
 for batch_no,(indices,xcpu) in enumerate(batches):
  active=[i for i in indices if len(paths[i])>1]
  if not active:continue
  x={k:v.cuda() for k,v in xcpu.items()}
  # Fixed and label-free: every multi-record gets exactly sorted candidate1.
  anchor_rows=[]
  for j,i in enumerate(indices):
   if len(paths[i])==1:anchor_rows.append(xcpu[1][j])
   else:
    rel=paths[i][1];im=read_rgb_image(Path(cfg['paths']['image_root'])/rel)
    anchor_rows.append(torch.from_numpy(loader.dataset.aug_img(im,1)[None]).float())
    actual_reads.append(dict(record_id=str(cache['ids'][i]),role='B_stage1_second_OCT',path=rel))
  anchor=torch.stack(anchor_rows).contiguous().cuda();assert anchor.stride()==x[1].stride()
  features=[[] for i in indices];reference=None
  for slot in range(max(len(paths[i]) for i in indices)):
   if slot==0:views=x[1]
   else:
    view_rows=[]
    for j,i in enumerate(indices):
     if slot>=len(paths[i]):view_rows.append(xcpu[1][j])
     else:
      rel=paths[i][slot];im=read_rgb_image(Path(cfg['paths']['image_root'])/rel)
      view_rows.append(torch.from_numpy(loader.dataset.aug_img(im,1)[None]).float())
      actual_reads.append(dict(record_id=str(cache['ids'][i]),role=f'B_stage2_candidate_{slot}',path=rel))
    views=torch.stack(view_rows).contiguous().cuda();assert views.stride()==x[1].stride()
   cap=forward({0:x[0],1:views},anchor=anchor)
   candidate_forwards+=1
   if reference is None:reference=cap
   else:fixed_B(reference,cap)
   for j,i in enumerate(indices):
    if slot<len(paths[i]):
     hi=cap['stage2_cls_1'][j].clone();features[j].append(hi)
     # Measurement only: A cached CLS never enters a B forward or B mean.
     err=float((hi.float()-flat[int(cache['offsets'][i])+slot]).abs().max())
     perview_max[i]=max(perview_max[i],err)
  pooled=torch.stack([torch.stack(bag).mean(0) for bag in features])
  assert all(len(bag)==len(paths[i]) for bag,i in zip(features,indices))
  cap=forward(x,anchor=anchor,override=pooled);fixed_B(reference,cap)
  assert torch.equal(cap['stage2_cls_1'],pooled)
  out=cpu(cap)
  for name,value in out.items():
   for j,i in enumerate(indices):
    if len(paths[i])==1:assert np.array_equal(value[j],aoutputs[name][i]),f'K1 changed in mixed batch: {name}'
    boutputs[name][i]=value[j]
  # Source-predicted unchanged path: first CFP / CFP->OCT INT. Do not force the altered path to change.
  for name in ['first_cls_0','first_scores_0','INT_1_0']:
   assert np.array_equal(out[name],aoutputs[name][indices]),f'fixed CFP path changed: {name}'
  DONE+=len(active);controls.append(dict(batch=batch_no,multi_records=len(active),B_mean_from_B_outputs_only=True,all_B_contexts_fixed=True,K1_exact=True,original_fc_route_inputs_verified=True))
  print(json.dumps(dict(stage='B',batch=batch_no,multi_done=DONE,seconds=time.monotonic()-START)),flush=True)
 assert DONE==37
 np.savez_compressed(OUT/'A_B_outputs.npz',ids=cache['ids'],labels=cache['labels'],candidate_counts=cache['candidate_counts'],OCT_per_view_B_vs_A_max_abs=perview_max,**{condition+'_'+k:v for condition,outputs in [('A',aoutputs),('B',boutputs)] for k,v in outputs.items()})
 save('B_controls.json',dict(batches=controls,additional_image_reads=actual_reads,mode='same original batches; inactive rows are unchanged numerical padding',B_candidate_forward_calls=candidate_forwards))
 STAGE='final_state_and_source_check'
 assert all(not p.requires_grad and p.grad is None for p in model.parameters()) and not any(m.training for m in model.modules())
 after=tensor_hash(model.state_dict().items());assert after==before
 assert all(sha(ROOT/rel)==h for rel,h in expected.items())
 assert sha(ref['checkpoint'])==protocol['checkpoint_SHA256']
 torch.cuda.synchronize()
 for hook in handles:hook.remove()
 save('completed.json',dict(state='completed',time_unix=time.time(),wall_seconds=time.monotonic()-START,B_seconds_including_final_checks=time.monotonic()-bstart,
 baseline_records=79,baseline_exact=True,multi_records_success=DONE,multi_records_failed=0,single_records_skipped=42,forward_calls=calls,B_candidate_forward_calls=candidate_forwards,
 state_tensor_count=len(model.state_dict()),state_SHA256_before=before,state_SHA256_after=after,checkpoint_SHA256_before=protocol['checkpoint_SHA256'],checkpoint_SHA256_after=protocol['checkpoint_SHA256'],
 sources_unchanged=True,all_parameters_and_buffers_unchanged=True,all_modules_eval=True,all_gradients_none=True,grad_enabled=torch.is_grad_enabled(),optimizer_created=False,backward=0,training_updates=0,
 GPU=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),cpu_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 no_Test=True,no_train_images_or_features_read=True,no_ABMIL_repeated=True,no_image_hash_recalculation=True,no_all_A_CLS_reextraction=True,A_cached_CLS_never_used_in_B=True))
 print(json.dumps(dict(state='completed',seconds=time.monotonic()-START)),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,error_type=type(e).__name__,error=str(e),B_multi_records_success=DONE,elapsed_seconds=time.monotonic()-START))
  traceback.print_exc();sys.exit(1)
