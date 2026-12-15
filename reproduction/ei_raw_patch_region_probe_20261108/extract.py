"""Frozen ORIGINAL-baseline cache export only. No candidate model or fitting."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
import torch
from torch.utils.data import DataLoader,Subset
from cache_engine import ReplayEngine,exact
from raw_regions import regions
import subprocess
START=time.monotonic();STAGE='source';READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def main():
 global STAGE
 from reproduce import seed_all
 from data import build_dataloader
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Frozen original baseline only, no ProKeR execution',updates=0))
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied'
 p=read(H/'export_protocol.json');expected=read(H/'input_manifest.json')
 for path,want in expected.items():assert sha(path)==want,path;READS[path]=want
 for n,want in read(H/'payload_SHA256.json').items():assert sha(H/n)==want,n;READS[str(H/n)]=want
 cfg=read(p['configuration']);q=read(p['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=5*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt');model=proc.model.cuda().eval();model.requires_grad_(False)
 bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True);assert bundle['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state(model);assert before==p['original_model_state'];engine=ReplayEngine(model,None) # No candidate module instantiated.
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 paired={s:arr(p['paired_'+s]) for s in ['train','val']};ref=arr(p['reference_outputs']);baseline={s:arr(p['reference_'+s]) for s in ['train','val']}
 tids={r for r,_ in train.dataset.lst};vids={r for r,_ in val.dataset.lst};assert len(tids)==610 and len(vids)==79 and not tids&vids
 index={}
 for i,(rid,label) in enumerate(train.dataset.lst):index.setdefault(rid,i)
 assert len(paired['train']['ids'])==610 and set(paired['train']['ids'])==tids
 unique=DataLoader(Subset(train.dataset,[index[str(r)] for r in paired['train']['ids']]),batch_size=8,shuffle=False,num_workers=0)
 loaders={'val':val,'train':unique};torch.cuda.reset_peak_memory_stats();outputs={}
 try:
  with torch.inference_mode():
   for split in ['val','train']:
    STAGE='verify79_baseline' if split=='val' else 'export610_frozen_baseline';ids_all=[];ys=[];counts=[];z=[];mean=[];cfp=[];octs=[];g=[];views=[];offset=[0];pos=0;cfp_regions=[];oct_regions=[];raw_features=[]
    for ids,xs,y in loaders[split]:
     # capture expects the official dataset object for path/preprocess access.
     source=val if split=='val' else train;rows,paths,_=engine.capture(source,ids,xs)
     hf=rows[0]['clsF'];ho=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(pp))]).mean(0) for j,pp in enumerate(paths)])
     stop=pos+len(ids);cache=paired[split]
     assert list(ids)==cache['ids'][pos:stop].tolist() and np.array_equal(y.numpy(),cache['labels'][pos:stop])
     assert np.array_equal(hf.float().cpu().numpy(),cache['cfp'][pos:stop]) and np.array_equal(ho.float().cpu().numpy(),cache['oct_mean'][pos:stop]),'Original CLS differs from paired feature cache'
     fr=regions(rows[0]['normF']);ors=[regions(rr['normO']) for rr in rows]
     cfp_regions.extend(fr.cpu().numpy())
     for j,pp in enumerate(paths):
      valid=torch.stack([ors[k][j] for k in range(len(pp))]);oct_regions.extend(valid.cpu().numpy());raw_features.append(torch.cat([fr[j].reshape(-1),valid.mean(0).reshape(-1)]).cpu().numpy())
     r=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO']);bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(pp))]) for j,pp in enumerate(paths)]
     corrected=engine.median(r['OCT'],bags);final=(torch.stack([r['CFP'].float(),corrected],1)*r['route'].unsqueeze(-1)).sum(1);exact(final,engine.teacher(rows,paths),'native frozen teacher replay')
     if split=='val':assert np.array_equal(final.float().cpu().numpy(),ref['median'][pos:stop]) and np.array_equal(r['mean'].float().cpu().numpy(),ref['mean'][pos:stop])
     ids_all+=list(ids);ys+=y.tolist();counts+=list(map(len,paths));z.append(final.float().cpu().numpy());mean.append(r['mean'].float().cpu().numpy());cfp.append(r['CFP'].float().cpu().numpy());octs.append(r['OCT'].float().cpu().numpy());g.append(r['route'].float().cpu().numpy())
     for b in bags:views.extend(b.cpu().numpy());offset.append(len(views))
     pos=stop
     if pos%80==0 or pos==len(cache['ids']):print(json.dumps(dict(stage=STAGE,records=pos,views=len(views),seconds=time.monotonic()-START)),flush=True)
    assert len(ids_all)==len(cache['ids']) and np.array_equal(np.diff(offset),cache['candidate_counts'])
    result=dict(ids=np.array(ids_all),labels=np.array(ys),counts=np.array(counts),offsets=np.array(offset),baseline_logits=np.concatenate(z),native_mean_logits=np.concatenate(mean),CFP_logits=np.concatenate(cfp),OCT_mean_logits=np.concatenate(octs),route=np.concatenate(g),native_per_view_OCT_logits=np.asarray(views,dtype=np.float32))
    for k in result:assert np.array_equal(result[k],baseline[split][k]),'Baseline mismatch:'+k
    result.update(CFP_regions=np.asarray(cfp_regions,dtype=np.float32),OCT_regions=np.asarray(oct_regions,dtype=np.float32),raw_regions=np.asarray(raw_features,dtype=np.float32))
    assert result['raw_regions'].shape==(len(ids_all),6144) and np.isfinite(result['raw_regions']).all()
    assert all(np.isfinite(result[k]).all() for k in ['baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits'])
    with (H/f'{split}_raw_regions.npz').open('xb') as f:np.savez_compressed(f,**result)
    outputs[split]=dict(records=pos,views=len(views),path=str(H/f'{split}_raw_regions.npz'),sha256=sha(H/f'{split}_raw_regions.npz'))
   assert outputs['train']['records']==610 and outputs['train']['views']==952 and outputs['val']['records']==79
  assert before==state(model) and all(v.grad is None for v in model.parameters()) and all(not m.training for m in model.modules()) and all(sha(k)==v for k,v in READS.items())
  save('frozen_state.json',dict(before=before,after=state(model),all_original_parameters_buffers_unchanged=True,all_eval=True,all_grad_None=True))
  save('completed.json',dict(state='completed',outputs=outputs,all79_original_logits_exact=True,all_train_val_CLS_exact=True,original_state_unchanged=True,training_updates=0,optimizer_instances=0,ProKeR_fitting=0,classification_metrics=0,Test=False,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),inputs=READS,next='STOP; cache export only'))
  print('COMPLETED_FROZEN_BASELINE_EXPORT_ONLY',flush=True)
 finally:engine.close()
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,seconds=time.monotonic()-START,next='STOP_NO_RETRY'));raise
