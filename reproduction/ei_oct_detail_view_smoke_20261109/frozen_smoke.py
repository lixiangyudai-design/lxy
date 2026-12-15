"""Eight training records, 76 valid local views, frozen native EI only.

No optimizer, backward, model changes, Test, or local-view classification report.
Reuses exact previously audited model construction and anchored EI forward.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os,json,hashlib,time,traceback,subprocess,gc
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

H=Path(__file__).resolve().parent;ROOT=H.parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
START=time.monotonic();STAGE='start';READS={};IMAGE_READS={};FORWARDS=0

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def track(p,want=None):
 p=Path(p);s=sha(p)
 if want is not None:assert s==want,'SHA mismatch:'+str(p)
 READS[str(p)]=s;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def arr(p):
 track(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(**x):print(json.dumps(dict(stage=STAGE,seconds=round(time.monotonic()-START,3),**x)),flush=True)
def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def npz(n,**a):
 with (H/n).open('xb') as f:np.savez_compressed(f,**a)


def main():
 global STAGE,FORWARDS
 save('started.json',dict(pid=os.getpid(),started_unix=time.time(),scope='8trainingrecords/76validlocalviews;zero training'))
 p=read(H/'protocol.json')
 assert p['valid_local_views']==76 and len(p['cases'])==len(p['records'])==8
 for n,w in read(H/'payload_SHA256.json').items():track(H/n,w)
 assert os.environ.get('EI_USE_SDPA')=='1'
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied; STOP'
 import shutil
 assert shutil.disk_usage(H).free>512*1024**2,'Insufficient disk; STOP, no cleanup'
 OLD=ROOT/p['core_reference_dir'];sys.path.insert(0,str(OLD))
 for fn in ['cache_engine.py','integration_helpers.py','median_readout.py']:
  track(OLD/fn)
 q=read(ROOT/p['source_protocol'])
 for path,w in read(OLD/'input_manifest.json').items():
  assert 'mmc-amd_test' not in path.lower() and '/test/' not in path.lower()
  track(path,w)
 cfg=read(q['configuration']);resume=read(q['resume_reference'])
 meta_path=track(OLD/'train_metadata.npz',p['original_metadata_sha256'])
 metadata=arr(meta_path);paired=arr(q['paired_train'])
 assert len(metadata['ids'])==610 and np.array_equal(metadata['ids'],paired['ids'])
 ids=[c['record_id'] for c in p['cases']]
 assert len(set(ids))==8 and ids==[r['record_id'] for r in p['records']]
 lookup={str(v):i for i,v in enumerate(metadata['ids'])};idx=np.array([lookup[r] for r in ids])
 assert all(c['split']=='train' for c in p['cases'])
 tp=dict(cfg['training_params']);tp['num_workers']=0
 assert tp['img_size']==448 and tp['modality_idx']==[0,1] and tp['n_class']==4
 from reproduce import seed_all
 from data import build_dataloader
 import data.dataset as ds_module
 from data.geometric_transformer import GeometricTransformer
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 from cache_engine import ReplayEngine,exact
 from integration_helpers import controlled_readout,frozen_forward
 from detail_view_interface import paired_pixels,plan_crops,view_tensor,split_ei_tokens
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=5*1024**3
 torch.set_grad_enabled(False);torch.cuda.reset_peak_memory_stats()
 STAGE='build_frozen_original';emit()
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
 assert not hasattr(proc,'opt'),'No optimizer permitted'
 model=proc.model.cuda().eval().requires_grad_(False)
 bundle=torch.load(resume['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==resume['base_checkpoint_sha256']
 model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state(model);assert before==p['original_model_state']==q['original_model_state']
 def full_count(module,args,out):
  global FORWARDS
  FORWARDS+=1
 counter_hook=model.register_forward_hook(full_count)
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 source_index={}
 for i,(rid,_) in enumerate(train.dataset.lst):source_index.setdefault(rid,i)
 assert len(source_index)==610 and set(ids)<=set(source_index)
 selected_loader=DataLoader(Subset(train.dataset,[source_index[r] for r in ids]),batch_size=8,shuffle=False,num_workers=0)
 image_root=Path(cfg['paths']['image_root'])
 allowed={str(image_root/k):v for k,v in p['image_pins'].items()}
 original_reader=ds_module.read_rgb_image
 def checked_reader(path):
  key=str(Path(path));assert key in allowed,'Out-of-scope image:'+key
  item=allowed[key]
  if key not in IMAGE_READS:
   track(path,item['file_SHA256']);IMAGE_READS[key]=0
  image=original_reader(path);assert list(image.shape)==item['decoded_shape']
  IMAGE_READS[key]+=1
  return image
 ds_module.read_rgb_image=checked_reader
 engine=ReplayEngine(model,None)
 try:
  with torch.inference_mode():
   STAGE='exact_selected_baseline'
   actual_ids,xs,y=next(iter(selected_loader));assert list(actual_ids)==ids
   assert np.array_equal(y.numpy(),metadata['labels'][idx]),'Training label alignment failed'
   rows,paths,first=engine.capture(train,actual_ids,xs)
   hf=rows[0]['clsF'];ho=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(pp))]).mean(0) for j,pp in enumerate(paths)])
   assert paths==[sorted(r['OCT_paths']) for r in p['records']]
   assert np.array_equal(hf.float().cpu().numpy(),paired['cfp'][idx]),'CFP CLS reference mismatch'
   assert np.array_equal(ho.float().cpu().numpy(),paired['oct_mean'][idx]),'OCT mean CLS reference mismatch'
   out=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO'])
   bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(pp))]) for j,pp in enumerate(paths)]
   corrected=engine.median(out['OCT'],bags)
   z=(torch.stack([out['CFP'].float(),corrected],1)*out['route'].unsqueeze(-1)).sum(1)
   for key,value in [('baseline_logits',z),('native_mean_logits',out['mean']),('CFP_logits',out['CFP']),('OCT_mean_logits',out['OCT']),('route',out['route'])]:
    assert np.array_equal(value.float().cpu().numpy(),metadata[key][idx]),'Cached baseline mismatch:'+key
   exact(z,engine.teacher(rows,paths),'Two-module teacher identity')
   assert all(n.shape[1:]==(1030,768) for n in [rows[0]['normF'],rows[0]['normO']])
   npz('selected_baseline.npz',ids=np.array(ids),cache_indices=idx,
       baseline_logits=z.float().cpu().numpy(),native_mean_logits=out['mean'].float().cpu().numpy(),
       CFP_logits=out['CFP'].float().cpu().numpy(),OCT_mean_logits=out['OCT'].float().cpu().numpy(),
       route=out['route'].float().cpu().numpy(),CFP_CLS=hf.float().cpu().numpy(),OCT_mean_CLS=ho.float().cpu().numpy())
   save('baseline_equivalence.json',dict(state='PASS_EXACT',training_records=8,
        IDs_labels_exact=True,CFP_CLS_exact=True,OCT_mean_CLS_exact=True,
        two_module_logits_exact=True,native_mean_logits_exact=True,branch_logits_route_exact=True,
        floating_tolerance=0,token_shape=[8,1030,768],classification_metrics='NOT_COMPUTED'))
   emit(baseline='PASS_EXACT',records=8)
   STAGE='prepare_only_selected_paired_pixels'
   pixel_pairs=[];boxes=[]
   for j,c in enumerate(p['cases']):
    assert paths[j][c['OCT_image_index']]==c['OCT_path']
    image=checked_reader(image_root/c['OCT_path']);assert image.shape[:2]==(c['height'],c['width'])
    pix=paired_pixels(image,GeometricTransformer.resize);bb=plan_crops(*image.shape[:2])
    assert len(bb)==c['local_views_per_arm']
    pixel_pairs.append(pix);boxes.append(bb)
   assert 2*sum(map(len,boxes))==76
   x={k:v.float().contiguous().cuda() for k,v in xs.items()}
   features=[];means=[];keys=[];checks=[];dtype_seen=set();padded=0
   engine.capture_enabled=True
   with controlled_readout(model) as ctx:
    base,base_cls,prompt0=frozen_forward(model,x,ctx)
    for modality in [0,1]:exact(base[1][modality],first[modality],'Stage1 source identity')
    exact(base_cls['0'],rows[0]['clsF'],'CFP anchor identity')
    original_O_norm=engine.cap['norms']['1'].clone()
    assert all(t.shape==(8,1,768) for t in prompt0.values())
    npz('fixed_INT_prompts.npz',**{k:v.float().cpu().numpy() for k,v in prompt0.items()})
    for condition_index,condition in enumerate(['source','degraded448']):
     for slot in range(max(map(len,boxes))):
      STAGE='frozen_local_'+condition
      batch=[];valid=[]
      for j,bb in enumerate(boxes):
       if slot<len(bb):
        native=pixel_pairs[j][condition_index];b=bb[slot]
        tensor=view_tensor(native,b,GeometricTransformer.resize)
        # Actual dataset eval, not a separately approximated pixel pipeline.
        direct=torch.from_numpy(train.dataset.aug_img(native[b.y0:b.y1,b.x0:b.x1].copy(),1)).float().contiguous()
        assert torch.equal(tensor,direct),'Local preprocessing differs from dataset'
        batch.append(tensor.unsqueeze(0));valid.append(True)
       else:batch.append(xs[1][j].float().contiguous());valid.append(False);padded+=1
      view=torch.stack(batch).float().contiguous().cuda()
      assert view.shape==x[1].shape and view.stride()==x[1].stride()
      result,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
      for modality in [0,1]:exact(result[1][modality],first[modality],'Fixed first-stage scores')
      assert all(torch.equal(pr[k],prompt0[k]) for k in prompt0),'INT input changed'
      exact(cls['0'],rows[0]['clsF'],'Fixed CFP CLS');exact(result[2][0],rows[0]['scoreF'],'Fixed CFP head')
      exact(engine.cap['tokens']['0'],rows[0]['F'],'Fixed CFP prefinal tokens')
      tokens=engine.cap['norms']['1'];dtype_seen.add(str(tokens.dtype))
      local_cls,patch=split_ei_tokens(tokens)
      exact(local_cls,cls['1'],'Native OCT CLS capture')
      assert not torch.is_grad_enabled() and all(not m.training for m in model.modules())
      for j,yes in enumerate(valid):
       if not yes:
        exact(tokens[j],original_O_norm[j],'Padded lane source identity');continue
       b=boxes[j][slot];keys.append(dict(record_id=ids[j],OCT_path=p['cases'][j]['OCT_path'],
          OCT_image_index=p['cases'][j]['OCT_image_index'],condition=condition,crop_index=b.index,
          y0=b.y0,y1=b.y1,x0=b.x0,x1=b.x1))
       features.append(local_cls[j].float().cpu().numpy().copy())
       means.append(patch[j].float().mean(0).cpu().numpy().copy())
      checks.append(dict(condition=condition,slot=slot,valid_views=sum(valid),padded_lanes=8-sum(valid),
         shape=list(view.shape),tokens=list(tokens.shape),dtype=str(tokens.dtype),INT_exact=True,
         stage1_exact=True,CFP_exact=True,preprocess_exact=True))
      emit(condition=condition,slot=slot,valid_exports=len(keys))
   assert len(keys)==len(features)==len(means)==76
   features=np.stack(features);means=np.stack(means)
   assert features.shape==means.shape==(76,768) and np.isfinite(features).all() and np.isfinite(means).all()
   npz('paired_local_features.npz',CLS=features,Patch_mean=means,
       record_id=np.array([r['record_id'] for r in keys]),OCT_path=np.array([r['OCT_path'] for r in keys]),
       condition=np.array([r['condition'] for r in keys]),crop_index=np.array([r['crop_index'] for r in keys]),
       boxes_yxyx=np.array([[r['y0'],r['y1'],r['x0'],r['x1']] for r in keys],dtype=np.int64))
   save('view_provenance.json',keys);save('per_forward_checks.json',checks)
   save('local_export_receipt.json',dict(valid_views=76,padded_lanes=padded,
       local_model_calls=len(checks),physical_OCT_lanes=sum(c['valid_views']+c['padded_lanes'] for c in checks),
       output_CLS_shape=list(features.shape),patch_mean_shape=list(means.shape),
       raw_patch_shape_per_view=[1024,768],actual_token_dtypes=sorted(dtype_seen),
       INT_inputs_all_exact=True,first_stage_all_exact=True,CFP_all_exact=True,
       local_classification_logits_saved=False,metrics_computed=False))
   STAGE='final_frozen_state'
   after=state(model);assert after==before
   assert all(v.grad is None and not v.requires_grad for v in model.parameters())
   assert all(not m.training for m in model.modules())
   save('frozen_state.json',dict(before=before,after=after,original_parameters_buffers_unchanged=True,
       all_original_grad_None=True,all_eval=True,optimizer_instances=0,backward_calls=0))
  engine.close();counter_hook.remove();del model,proc,bundle;gc.collect();torch.cuda.empty_cache()
  assert all(sha(k)==v for k,v in READS.items())
  save('completed.json',dict(state='completed',completed_unix=time.time(),records=8,valid_local_views=76,
      full_model_forward_calls=FORWARDS,elapsed_seconds=time.monotonic()-START,
      peak_reserved_bytes=torch.cuda.max_memory_reserved(),original_state_unchanged=True,
      all_original_files_unchanged=True,baseline_exact=True,INT_CFP_stage1_exact=True,
      raw_image_paths_read=len(IMAGE_READS),raw_image_read_counts=IMAGE_READS,
      inputs=READS,training_updates=0,optimizer_instances=0,backward_calls=0,Test=False,
      classification_metrics=0,performance_effect='NOT_EVALUATED',next='STOP;downloadsmalloutputsandindependentlyverify',keep_server_on=True))
  emit(state='COMPLETED_FROZEN_ONLY')
 finally:
  ds_module.read_rgb_image=original_reader
  engine.close();counter_hook.remove()


if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,type=type(e).__name__,message=str(e),
       traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START,
       training_updates=0,automatic_retry=False,next='STOP_NO_RETRY'));raise
