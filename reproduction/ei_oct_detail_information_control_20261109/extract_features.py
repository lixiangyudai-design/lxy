"""Frozen training-only detail extraction. Partial OCT path must pass exact
previous76view replay before full610 training extraction. No optimization.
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
START=time.monotonic();STAGE='start';READS={};IMAGE_READS={}
FULL=0;PARTIAL=0;PARTIAL_LANES=0
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8388608),b''):h.update(x)
 return h.hexdigest()
def track(p,w=None):
 p=Path(p);v=sha(p)
 if w is not None:assert v==w,'SHA:'+str(p)
 READS[str(p)]=v;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def arr(p):
 track(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,d):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def npz(n,**a):
 with (H/n).open('xb') as f:np.savez_compressed(f,**a)
def emit(**d):print(json.dumps(dict(stage=STAGE,seconds=round(time.monotonic()-START,3),**d)),flush=True)
def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()


def main():
 global STAGE,FULL,PARTIAL,PARTIAL_LANES
 save('started.json',dict(pid=os.getpid(),unix=time.time(),phase='train_only_frozen_extraction',updates=0))
 p=read(H/'protocol.json');scope=read(H/'train_image_scope.json')
 assert len(scope['records'])==610 and all(r['split']=='train' for r in scope['records'])
 for n,w in read(H/'payload_SHA256.json').items():track(H/n,w)
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied;stop'
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_bf16_supported()
 import shutil
 assert shutil.disk_usage(H).free>1024**3
 OLD=ROOT/p['source']['core_dir'];sys.path.insert(0,str(OLD))
 for n in ['cache_engine.py','integration_helpers.py','median_readout.py']:track(OLD/n)
 oldp=read(ROOT/p['source']['old_protocol'])
 for path,w in read(OLD/'input_manifest.json').items():
  assert 'mmc-amd_test' not in path.lower() and '/test/' not in path.lower();track(path,w)
 track(OLD/'train_metadata.npz',p['source']['train_metadata_SHA256'])
 meta=arr(OLD/'train_metadata.npz');paired=arr(oldp['paired_train'])
 assert len(meta['ids'])==610 and np.array_equal(meta['ids'],paired['ids'])
 cfg=read(oldp['configuration']);resume=read(oldp['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 from reproduce import seed_all
 from data import build_dataloader
 import data.dataset as ds
 from data.geometric_transformer import GeometricTransformer
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 from cache_engine import ReplayEngine,exact
 from integration_helpers import controlled_readout,frozen_forward
 from detail_view_interface import paired_pixels,plan_crops,view_tensor,split_ei_tokens
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);torch.set_grad_enabled(False)
 os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt'];torch.cuda.reset_peak_memory_stats()
 STAGE='build_frozen';emit()
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval().requires_grad_(False)
 bundle=torch.load(resume['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==resume['base_checkpoint_sha256']
 model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state(model);assert before==p['frozen']['state']==oldp['original_model_state']
 def full_counter(module,args,out):
  global FULL
  FULL+=1
 fh=model.register_forward_hook(full_counter)
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 lookup={}
 for i,(rid,_) in enumerate(train.dataset.lst):lookup.setdefault(rid,i)
 assert set(lookup)==set(meta['ids'])=={r['record_id'] for r in scope['records']}
 record_scope={r['record_id']:r for r in scope['records']}
 img_root=Path(cfg['paths']['image_root']);allowed={str(img_root/k):v for k,v in scope['image_pins'].items()}
 oldreader=ds.read_rgb_image
 def reader(path):
  key=str(Path(path));assert key in allowed,'Out of train image scope:'+key
  if key not in IMAGE_READS:track(path,allowed[key]['file_SHA256']);IMAGE_READS[key]=0
  im=oldreader(path);assert list(im.shape)==allowed[key]['decoded_shape'];IMAGE_READS[key]+=1;return im
 ds.read_rgb_image=reader
 engine=ReplayEngine(model,None);index={str(r):i for i,r in enumerate(meta['ids'])}

 def partial(view,prompt):
  global PARTIAL,PARTIAL_LANES
  assert view.ndim==5 and view.shape[1:]==(1,3,448,448) and prompt.shape==(len(view),1,768)
  assert not torch.is_grad_enabled() and all(not q.training for q in model.modules())
  with torch.autocast('cuda',dtype=torch.bfloat16):
   bb=model.second_backbones['1'].backbone;name=model.backbone_names['1'];b,i,c,h,w=view.shape
   x=model.forward_pre_blocks(view.view(b*i,c,h,w),bb,name)
   x=x.view(b,i,-1,model.proj_dim)
   x=model.forward_blocks(x,bb,name,prompt.unsqueeze(1).expand(-1,i,-1,-1))
   x=model.forward_post_blocks(x.view(b*i,*x.shape[2:]),bb,name)
  PARTIAL+=1;PARTIAL_LANES+=b
  split_ei_tokens(x);return x

 def global_batch(ids,xs):
  ix=np.array([index[str(r)] for r in ids]);x={k:v.float().contiguous().cuda() for k,v in xs.items()}
  paths=[sorted(record_scope[str(r)]['OCT_paths']) for r in ids]
  engine.capture_enabled=True
  with controlled_readout(model) as ctx:
   base,cls,pr=frozen_forward(model,x,ctx)
   nf=engine.cap['norms']['0'].clone();no=engine.cap['norms']['1'].clone();hf=cls['0'].clone()
   native=partial(x[1],pr['1_0']);exact(native,no,'Partial OCT vs native complete forward')
   featurebags=[[cls['1'][j].clone()] for j in range(len(ids))]
   scorebags=[[base[2][1][j].float().clone()] for j in range(len(ids))]
   global_image_cls=[[cls['1'][j].float().cpu().numpy().copy()] for j in range(len(ids))]
   for slot in range(1,max(map(len,paths))):
    views=[train.dataset.aug_img(reader(img_root/(pp[slot] if slot<len(pp) else pp[0])),1)[None] for pp in paths]
    view=torch.from_numpy(np.stack(views)).float().contiguous().cuda();t=partial(view,pr['1_0']);hh=t[:,0]
    with torch.autocast('cuda',dtype=torch.bfloat16):ss=model.second_backbones['1'].fc(t.view(len(t),1,*t.shape[1:]).mean(1)[:,0])
    for j,pp in enumerate(paths):
     if slot<len(pp):featurebags[j].append(hh[j]);scorebags[j].append(ss[j].float());global_image_cls[j].append(hh[j].float().cpu().numpy().copy())
   ho=torch.stack([torch.stack(b).mean(0) for b in featurebags]);out=engine.pooled(hf,ho,nf,no)
   corrected=engine.median(out['OCT'],[torch.stack(b) for b in scorebags])
   z=(torch.stack([out['CFP'].float(),corrected],1)*out['route'].unsqueeze(-1)).sum(1)
   for k,v in [('baseline_logits',z),('native_mean_logits',out['mean']),('CFP_logits',out['CFP']),('OCT_mean_logits',out['OCT']),('route',out['route'])]:assert np.array_equal(v.float().cpu().numpy(),meta[k][ix]),'610baseline:'+k
   assert np.array_equal(hf.float().cpu().numpy(),paired['cfp'][ix]) and np.array_equal(ho.float().cpu().numpy(),paired['oct_mean'][ix])
   return x,pr['1_0'].clone(),paths,global_image_cls

 try:
  with torch.inference_mode():
   STAGE='exact_partial_replay_previous76'
   SM=ROOT/p['source']['smoke_dir'];sm=read(SM/'protocol.json');sm_done=read(SM/'completed.json')
   assert sm_done['state']=='completed' and read(SM/'pipeline_exit.json')['exit_code']==0 and sm_done['original_state_unchanged']
   old_manifest=read(SM/'result_manifest.json');track(SM/'paired_local_features.npz',old_manifest['paired_local_features.npz'])
   oldfeatures=arr(SM/'paired_local_features.npz');ixold={(str(r),str(c),int(k)):i for i,(r,c,k) in enumerate(zip(oldfeatures['record_id'],oldfeatures['condition'],oldfeatures['crop_index']))}
   ids0=[c['record_id'] for c in sm['cases']]
   trial=DataLoader(Subset(train.dataset,[lookup[r] for r in ids0]),batch_size=8,shuffle=False,num_workers=0)
   ids,xs,_=next(iter(trial));x,prompt,_,_=global_batch(ids,xs)
   pixels=[];boxes=[];replayed=0
   for case in sm['cases']:
    im=reader(img_root/case['OCT_path']);pixels.append(paired_pixels(im,GeometricTransformer.resize));boxes.append(plan_crops(*im.shape[:2]))
   for ci,condition in enumerate(['source','degraded448']):
    for slot in range(max(map(len,boxes))):
     batch=[]
     for j,bb in enumerate(boxes):batch.append(view_tensor(pixels[j][ci],bb[slot],GeometricTransformer.resize)[None] if slot<len(bb) else xs[1][j].float().contiguous())
     t=partial(torch.stack(batch).float().contiguous().cuda(),prompt)
     for j,bb in enumerate(boxes):
      if slot<len(bb):
       o=ixold[(ids0[j],condition,slot)]
       assert np.array_equal(t[j,0].float().cpu().numpy(),oldfeatures['CLS'][o]),'Partial76CLS mismatch'
       assert np.array_equal(t[j,5:1029].float().mean(0).cpu().numpy(),oldfeatures['Patch_mean'][o]),'Partial76Patchmean mismatch'
       replayed+=1
   assert replayed==76
   save('partial_encoder_equivalence.json',dict(state='PASS_EXACT',previous_views=76,CLS_exact=True,Patchmean_exact=True,
      native_global_OCT_exact=True,original_model_unchanged=True,not_an_extra_training_step=True))
   del pixels,boxes,t,batch,oldfeatures,trial,x,prompt;gc.collect();torch.cuda.empty_cache()
   STAGE='extract_train610';emit(partial76='PASS_EXACT')
   loader=DataLoader(Subset(train.dataset,[lookup[str(r)] for r in meta['ids']]),batch_size=8,shuffle=False,num_workers=0)
   all_source=[];all_degraded=[];all_boxes=[];crop_offsets=[0];record_offsets=[0];all_paths=[]
   image_source=[];image_degraded=[];record_source=[];record_degraded=[];global_images=[];seen=[]
   for batchno,(ids,xs,y) in enumerate(loader):
    pos=len(seen);assert list(ids)==meta['ids'][pos:pos+len(ids)].tolist() and np.array_equal(y.numpy(),meta['labels'][pos:pos+len(ids)])
    x,prompt,paths,gcls=global_batch(ids,xs)
    # Each original image stays an independent inner bag; crops are not records.
    local=[];queue=[]
    for j,pp in enumerate(paths):
     image_group=[]
     for image_index,path in enumerate(pp):
      im=reader(img_root/path);pair=paired_pixels(im,GeometricTransformer.resize);bb=plan_crops(*im.shape[:2])
      image_group.append(dict(path=path,pixels=pair,boxes=bb,features=[None,None]))
      for b in bb:queue.append((j,image_index,b.index))
     local.append(image_group)
    for ci in [0,1]:
     for start in range(0,len(queue),8):
      actual=queue[start:start+8];padded=actual+[actual[0]]*(8-len(actual))
      batch=[];source_rows=[]
      for j,ii,kk in padded:
       item=local[j][ii];batch.append(view_tensor(item['pixels'][ci],item['boxes'][kk],GeometricTransformer.resize)[None]);source_rows.append(j)
      view=torch.stack(batch).float().contiguous().cuda();pr=prompt[torch.tensor(source_rows,device=prompt.device)]
      tokens=partial(view,pr)
      for v,(j,ii,kk) in enumerate(actual):
       item=local[j][ii]
       if item['features'][ci] is None:item['features'][ci]=[None]*len(item['boxes'])
       item['features'][ci][kk]=tokens[v,0].float().cpu().numpy().copy()
    for j,rid in enumerate(ids):
     rs=[];rd=[]
     for ii,item in enumerate(local[j]):
      s=np.stack(item['features'][0]);d=np.stack(item['features'][1]);assert s.shape==d.shape==(len(item['boxes']),768)
      assert np.isfinite(s).all() and np.isfinite(d).all()
      all_source.extend(s);all_degraded.extend(d)
      all_boxes.extend([[b.y0,b.y1,b.x0,b.x1] for b in item['boxes']]);crop_offsets.append(crop_offsets[-1]+len(s))
      isrc=s.astype(np.float64).mean(0).astype(np.float32);ideg=d.astype(np.float64).mean(0).astype(np.float32)
      image_source.append(isrc);image_degraded.append(ideg);rs.append(isrc);rd.append(ideg)
      all_paths.append(item['path']);global_images.append(gcls[j][ii])
     record_source.append(np.stack(rs).astype(np.float64).mean(0).astype(np.float32))
     record_degraded.append(np.stack(rd).astype(np.float64).mean(0).astype(np.float32));record_offsets.append(len(all_paths));seen.append(str(rid))
    del local,queue,tokens,batch,x,prompt;gc.collect()
    if batchno%10==0 or len(seen)==610:emit(records=len(seen),image_bags=len(all_paths),view_pairs=crop_offsets[-1])
   assert seen==meta['ids'].tolist() and len(all_paths)==952 and crop_offsets[-1]==4074 and record_offsets[-1]==952
   save('train_baseline_equivalence.json',dict(state='PASS_EXACT',records=610,original_two_module_logits=True,branch_scores_route=True,CFP_OCTmean_CLS=True))
   npz('train_features.npz',ids=meta['ids'],labels=meta['labels'],baseline_logits=meta['baseline_logits'],
       global_CFP=paired['cfp'],global_OCT=paired['oct_mean'],SOURCE_DETAIL=np.stack(record_source),DEGRADED448_DETAIL=np.stack(record_degraded))
   npz('train_image_features.npz',record_ids=meta['ids'],record_offsets=np.array(record_offsets),OCT_paths=np.array(all_paths),
       source_image_CLS=np.stack(image_source),degraded_image_CLS=np.stack(image_degraded),global_image_CLS=np.stack(global_images),crop_offsets=np.array(crop_offsets))
   # Retain detailed frozen evidence on server; no large weights or images.
   npz('train_per_view_evidence.npz',record_ids=meta['ids'],record_offsets=np.array(record_offsets),OCT_paths=np.array(all_paths),crop_offsets=np.array(crop_offsets),
       boxes_yxyx=np.array(all_boxes),source_CLS=np.asarray(all_source),degraded_CLS=np.asarray(all_degraded))
   STAGE='frozen_state_final';after=state(model);assert before==after and all(v.grad is None and not v.requires_grad for v in model.parameters()) and all(not z.training for z in model.modules())
   save('frozen_state.json',dict(before=before,after=after,original_parameters_buffers_unchanged=True,all_grad_None=True,all_eval=True))
  engine.close();fh.remove();del engine,model,proc,bundle;gc.collect();torch.cuda.empty_cache()
  assert all(sha(k)==v for k,v in READS.items())
  outputs={n:dict(bytes=(H/n).stat().st_size,sha256=sha(H/n)) for n in ['train_features.npz','train_image_features.npz','train_per_view_evidence.npz']}
  save('completed.json',dict(state='completed',phase='train_only_frozen_extraction',records=610,OCT_images=952,paired_view_positions=4074,
     valid_local_views=8148,partial76_exact=True,all610baseline_exact=True,full_model_calls=FULL,partial_OCT_calls=PARTIAL,partial_OCT_lanes=PARTIAL_LANES,
     original_state_unchanged=True,original_files_unchanged=True,inputs=READS,outputs=outputs,
     raw_image_paths_read=len(IMAGE_READS),training_updates=0,backward_calls=0,optimizer_instances=0,Test=False,
     validation_records_read_or_inferred=0,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),
     next='Downloadaggregates;fixed3CPUheads only; no val unlessinternalgatepasses',keep_server_on=True))
  emit(state='COMPLETED_TRAIN_FEATURE_EXTRACTION')
 finally:ds.read_rgb_image=oldreader;engine.close();fh.remove()


if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-START,
      training_updates=0,next='STOP_NO_RETRY'));raise
