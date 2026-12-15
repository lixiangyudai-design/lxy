"""Load frozen EI, run official79 records, verify live aggregation exactly."""
from pathlib import Path
import hashlib,importlib.util,json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];sys.path.insert(0,str(ROOT))
import torch
from integration_helpers import controlled_readout,frozen_forward
from median_readout import CenteredMedianEvidence
START=time.monotonic();STAGE='provenance';READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(items):
 h=hashlib.sha256()
 for n,t in sorted(items):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def main():
 global STAGE
 from reproduce import seed_all
 from data import build_dataloader
 from data.dataset import read_rgb_image
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Frozen live79 verification',training_updates=0))
 p=read(H/'protocol.json');expected=read(H/'input_manifest.json');expected.update(read(H/'supplement_input_hashes_20261105.json'))
 for path,digest in expected.items():assert sha(path)==digest,path;READS[path]=digest
 for n in ['probe.py','median_readout.py','integration_helpers.py','pre_execution_review.json']:READS[str(H/n)]=sha(H/n)
 assert sha(H/'offline_reference.npz')==p['offline_reference_sha256']
 q=read(p['resume_reference']);cfg=read(p['configuration_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert tp['batch_size']==8 and tp['img_size']==448 and os.environ.get('EI_USE_SDPA')=='1'
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=5*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 ref=arr(H/'offline_reference.npz');features=arr(p['per_OCT_reference']);components=arr(p['component_reference'])
 assert len(loader.dataset)==79 and [rid for rid,_ in loader.dataset.lst]==ref['ids'].tolist()
 assert all(np.array_equal(ref[k],components[k]) for k in ['ids','labels','single']) and np.array_equal(ref['mean'],components['fused'])
 assert all(np.array_equal(features[k],ref[k]) for k in ['ids','labels']) and np.array_equal(features['candidate_counts'],ref['counts'])
 STAGE='load_frozen_original'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 checkpoint=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert checkpoint['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(checkpoint['adapter_state'],strict=True)
 before=state(model.state_dict().items());assert before==p['model_state_sha256']
 cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all();op=CenteredMedianEvidence().cuda().eval()
 assert sum(v.numel() for v in op.parameters())==0 and len(op.state_dict())==0
 assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
 ctx_score={'bags':None,'calls':0,'median_calls':0};outputs={k:[] for k in ['single','mean','median']};rids=[];ys=[];all_counts=[];flat_scores=[];offsets=[0];batch_checks=[]
 torch.cuda.reset_peak_memory_stats();STAGE='live_all79_equivalence'
 def count(module,args):ctx_score['calls']+=1
 count_hook=model.register_forward_pre_hook(count)
 def correction(module,args,out):
  if ctx_score['bags'] is None:return out
  ctx_score['median_calls']+=1;return op(out,ctx_score['bags'])
 correction_hook=model.second_backbones['1'].fc.register_forward_hook(correction)
 try:
  with controlled_readout(model) as ctx:
   pos=0
   for ids,xs,y in loader:
    ctx_score['bags']=None;x={k:v.float().contiguous().cuda() for k,v in xs.items()}
    a,c0,pr0=frozen_forward(model,x,ctx);paths=[sorted(rid.split(',')[1].split()) for rid in ids]
    bags=[[c0['1'][i].clone()] for i in range(len(ids))];scorebags=[[a[2][1][i].float().clone()] for i in range(len(ids))]
    for slot in range(1,max(map(len,paths))):
     views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(p_i[slot] if slot<len(p_i) else p_i[0])),1)[None] for p_i in paths]
     view=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert view.stride()==x[1].stride()
     extra,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
     assert torch.equal(cls['0'],c0['0']) and torch.equal(extra[2][0],a[2][0])
     assert all(torch.equal(pr[k],v) for k,v in pr0.items()) and all(torch.equal(extra[1][m],a[1][m]) for m in [0,1])
     for i,p_i in enumerate(paths):
      if slot<len(p_i):bags[i].append(cls['1'][i].clone());scorebags[i].append(extra[2][1][i].float().clone())
    bags=[torch.stack(b) for b in bags];scorebags=[torch.stack(b) for b in scorebags];pooled=torch.stack([b.mean(0) for b in bags])
    b,cb,pb=frozen_forward(model,x,ctx,pooled=pooled)
    ctx_score['bags']=scorebags;c,cc,pc=frozen_forward(model,x,ctx,pooled=pooled);ctx_score['bags']=None
    assert torch.equal(cb['0'],cc['0']) and torch.equal(cb['1'],cc['1']) and torch.equal(cb['1'],pooled)
    assert all(torch.equal(pc[k],v) for k,v in pb.items()) and all(torch.equal(pc[k],v) for k,v in pr0.items())
    assert torch.equal(b[2][0],c[2][0]) and torch.equal(b[3],c[3])
    assert all(torch.equal(b[1][m],c[1][m]) for m in [0,1])
    stop=pos+len(ids);assert list(ids)==ref['ids'][pos:stop].tolist() and np.array_equal(y.numpy(),ref['labels'][pos:stop])
    assert np.array_equal(c[2][1].float().cpu().numpy(),ref['median_OCT_scores'][pos:stop])
    assert np.array_equal(b[3].float().cpu().numpy(),ref['mean_route'][pos:stop])
    assert np.array_equal(b[2][0].float().cpu().numpy(),ref['cfp_scores'][pos:stop])
    for key,res in [('single',a),('mean',b),('median',c)]:
     value=res[0].float().cpu().numpy();assert np.array_equal(value,ref[key][pos:stop]),key;outputs[key].append(value)
    for j,(bag,scores) in enumerate(zip(bags,scorebags)):
     i=pos+j;lo,hi=map(int,features['offsets'][i:i+2]);assert np.array_equal(bag.float().cpu().numpy(),features['features'][lo:hi])
     assert len(bag)==ref['counts'][i];flat_scores.extend(scores.cpu().numpy());offsets.append(len(flat_scores))
    assert all(not m.training for m in model.modules()) and all(v.grad is None for v in model.parameters())
    batch_checks.append(dict(records=list(ids),INT_equal=True,first_stage_equal=True,CFP_CLS_and_scores_equal=True,mean_OCT_CLS_equal=True,original_route_equal=True,single_mean_median_logits_exact=True,OCT_score_dtypes=dict(original=str(b[2][1].dtype),corrected=str(c[2][1].dtype))))
    rids+=list(ids);ys+=y.tolist();all_counts+=list(map(len,bags));pos=stop
    print(json.dumps(dict(stage=STAGE,records=pos,seconds=round(time.monotonic()-START,2))),flush=True)
 finally:
  correction_hook.remove();count_hook.remove()
 assert pos==79 and len(flat_scores)==134 and len(offsets)==80 and ctx_score['median_calls']==10
 # Existing native per-image scores must also match; no feature-to-head approximation.
 old=arr(ROOT/'reproduction/ei_oct_deep_evidence_audit_20261025/native_val_per_view_components.npz')
 # Key and shape qualification is explicit, not inferred from filename.
 save('per_view_reference_schema.json',{k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in old.items()})
 flat=np.asarray(flat_scores,dtype=np.float32)
 expected_flat=[]
 import csv
 with (ROOT/'reproduction/ei_oct_deep_evidence_audit_20261025/逐图类别分数.csv').open(encoding='utf-8-sig',newline='') as f:rows=[r for r in csv.DictReader(f) if r['split']=='val']
 READS[str(ROOT/'reproduction/ei_oct_deep_evidence_audit_20261025/逐图类别分数.csv')]=sha(ROOT/'reproduction/ei_oct_deep_evidence_audit_20261025/逐图类别分数.csv')
 for rid in rids:
  vals=sorted([r for r in rows if r['record_id']==rid],key=lambda r:int(r['sorted_index']));expected_flat.extend([[float(v[f'OCT_native_logit_{k}']) for k in range(4)] for v in vals])
 assert np.array_equal(flat,np.asarray(expected_flat,dtype=np.float32))
 arrays=dict(ids=np.array(rids),labels=np.array(ys),counts=np.array(all_counts),offsets=np.array(offsets),native_per_view_OCT_scores=flat,**{k:np.concatenate(v) for k,v in outputs.items()})
 assert np.array_equal(arrays['median'][arrays['counts']<=2],arrays['mean'][arrays['counts']<=2])
 np.savez_compressed(H/'live_outputs.npz',**arrays)
 STAGE='state_immutability';after=state(model.state_dict().items());assert after==before
 assert all(v.grad is None for v in model.parameters()) and all(not m.training for m in model.modules())
 assert len(op.state_dict())==0 and all(sha(path)==digest for path,digest in READS.items())
 save('frozen_state_check.json',dict(before=before,after=after,all_original_parameters_and_buffers_unchanged=True,all_original_gradients_None=True,all_modules_eval=True,new_operator_parameters=0,new_operator_buffers=0))
 save('batch_equivalence.json',batch_checks);save('input_hashes.json',READS)
 spec=importlib.util.spec_from_file_location('metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
 metrics={k:mm.evaluate(arrays[k],arrays['labels'])['metrics']['softmax'] for k in ['single','mean','median']}
 save('metrics.json',metrics)
 save('completed.json',dict(state='completed',records=79,OCT_views=134,all_three_logits_bitwise_equal_offline=True,all66_single_two_OCT_logits_unchanged=True,all134_CLS_and_native_scores_exact=True,CFP_INT_mean_CLS_route_unchanged=True,original_state_unchanged=True,operator_parameters=0,training_updates=0,optimizer_instances=0,backward_calls=0,model_forward_calls=ctx_score['calls'],median_model_forward_calls=ctx_score['median_calls'],correct={k:int((arrays[k].argmax(1)==arrays['labels']).sum()) for k in ['single','mean','median']},elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch_version=torch.__version__,device=torch.cuda.get_device_name(0),completed_unix=time.time(),no_Test=True,next='STOP; arithmetic deployment verified, not independent validation or innovation proof'))
 print('COMPLETED_FROZEN_LIVE_MEDIAN_VERIFY',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,automatic_retry=False));raise
