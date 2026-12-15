"""One frozen source-gated export with existing adapter bypass; no optimization."""
import sys,os,time,gc,traceback,shutil
from common import *
sys.dont_write_bytecode=True
I=R/'ei_dsmil_patch_interface_20261108'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(I))
import torch
from torch.utils.data import DataLoader,Subset
from cache_engine import ReplayEngine,exact
START=time.monotonic();STAGE='initial';READ={}
def main():
 global STAGE
 save('export_started.json',dict(pid=os.getpid(),unix=time.time(),training=False,stage='M1-off frozen features'))
 READ.update(check_payload());initialize()
 protocol=load(H/'protocol.json');source=load(I/'protocol.json')
 pins=load(I/'input_manifest.json')
 for p,w in pins.items():assert sha(p)==w,p;READ[p]=w
 for p,w in load(H/'cache_pins.json').items():assert sha(p)==w,p;READ[p]=w
 ram=Path(protocol['ram_cache_root']);assert not ram.exists();assert shutil.disk_usage(ram.parent).free>int(protocol['new_cache_bytes_estimate'])+2*1024**3,'Insufficient RAM filesystem';ram.mkdir()
 from reproduce import seed_all
 from data import build_dataloader
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 cfg=load(source['configuration']);q=load(source['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 os.chdir(ROOT);seed_all(0);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval().requires_grad_(False)
 bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==q['base_checkpoint_sha256']
 model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state(model);assert before==source['original_model_state'];engine=ReplayEngine(model,None)
 loaders={s:build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],name,cfg['paths']['mapping_path'],False) for s,name in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]}
 meta={s:arrays(I/(s+'_metadata.npz')) for s in ['train','val']}
 index={}
 for j,(rid,y) in enumerate(loaders['train'].dataset.lst):index.setdefault(rid,j)
 assert len(index)==610 and len(loaders['val'].dataset.lst)==79
 assert not set(index)&{rid for rid,y in loaders['val'].dataset.lst}
 unique=DataLoader(Subset(loaders['train'].dataset,[index[str(r)] for r in meta['train']['ids']]),batch_size=8,shuffle=False,num_workers=0)
 def infer(loader,source_loader,reference,writer=None):
  allrows={k:[] for k in ['ids','labels','counts','baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits','OCT_paths']};offset=[0];pos=0
  for ids,xs,y in loader:
   rows,paths,_=engine.capture(source_loader,ids,xs)
   hf=rows[0]['clsF'];ho=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(pp))]).mean(0) for j,pp in enumerate(paths)])
   stop=pos+len(ids);assert list(ids)==reference['ids'][pos:stop].tolist() and np.array_equal(y.numpy(),reference['labels'][pos:stop])
   out=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO'])
   bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(pp))]) for j,pp in enumerate(paths)]
   corrected=engine.median(out['OCT'],bags)
   z=(torch.stack([out['CFP'].float(),corrected],1)*out['route'].unsqueeze(-1)).sum(1)
   exact(z,engine.teacher(rows,paths),'native median unchanged semantics')
   allrows['ids']+=list(ids);allrows['labels']+=y.tolist();allrows['counts']+=list(map(len,paths))
   for k,v in [('baseline_logits',z),('native_mean_logits',out['mean']),('CFP_logits',out['CFP']),('OCT_mean_logits',out['OCT']),('route',out['route'])]:allrows[k].extend(v.float().cpu().numpy())
   for j,pp in enumerate(paths):
    allrows['native_per_view_OCT_logits'].extend(bags[j].cpu().numpy());allrows['OCT_paths'].extend(pp);offset.append(offset[-1]+len(pp))
   if writer:
    def lossless(t):
     assert t.shape[1:]==(1030,768)
     x=t[:,5:1029].float().cpu().numpy();assert np.isfinite(x).all()
     assert x.dtype==np.float32
     return x
    writer[0][pos:stop]=lossless(rows[0]['normF']);op=[lossless(row['normO']) for row in rows]
    for j,pp in enumerate(paths):
     a=offset[pos+j];writer[1][a:a+len(pp)]=np.stack([op[k][j] for k in range(len(pp))])
   pos=stop
   if pos%80==0 or pos==len(reference['ids']):print(json.dumps(dict(stage=STAGE,records=pos,seconds=time.monotonic()-START)),flush=True)
  result={k:np.asarray(v) for k,v in allrows.items()};result['offsets']=np.asarray(offset)
  for k in ['baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits']:result[k]=result[k].astype(np.float32)
  assert np.array_equal(result['counts'],reference['counts']) and np.array_equal(result['offsets'],reference['offsets']) and np.array_equal(result['OCT_paths'],reference['OCT_paths'])
  return result
 try:
  with torch.inference_mode():
   STAGE='MSRA-on_authoritative79_equivalence'
   on=infer(loaders['val'],loaders['val'],meta['val'])
   assert set(on)==set(meta['val'])
   for k in on:assert np.array_equal(on[k],meta['val'][k]),'Authoritative79 mismatch:'+k
   save('baseline_reproduction.json',dict(MSRA_on_all79_metadata_arrays_exact=True,model_state=before,classification_labels_used_for_selection=False))
   model._smsa_enabled=False
   assert not model._smsa_enabled
   for s,loader in [('val',loaders['val']),('train',unique)]:
    STAGE='MSRA_off_'+s;reference=meta[s];N=len(reference['ids']);V=int(reference['offsets'][-1]);maps=[]
    for name,shape in [('CFP',(N,1024,768)),('OCT',(V,1024,768))]:
     path=H/f'off_{s}_{name}_patches.npy';assert not path.exists()
     target=ram/path.name;assert not target.exists();path.symlink_to(target)
     maps.append(np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=shape))
    result=infer(loader,loaders[s],reference,maps)
    for mm in maps:mm.flush()
    del maps
    with (H/f'off_{s}_metadata.npz').open('xb') as f:np.savez_compressed(f,**result)
   after=state(model);assert before==after
   assert all(not m.training for m in model.modules()) and all(not p.requires_grad and p.grad is None for p in model.parameters())
  save('frozen_backbone_check.json',dict(before=before,after=after,unchanged=True,gradients_None=True,updates=0,bypass='Only model._smsa_enabled=False; actual prefinal adapter invocation skipped for both branches',storage='Exact native FP32 postnorm values, no quantization, task-scoped RAM filesystem; persistent predictions and weights in task directory'))
 finally:engine.close()
 del engine,model,proc,bundle;gc.collect();torch.cuda.empty_cache()
 for p,w in READ.items():assert sha(p)==w,p
 new={str(p):sha(p) for p in H.glob('off_*') if p.is_file()}
 save('export_completed.json',dict(state='completed',elapsed_seconds=time.monotonic()-START,inputs=READ,inputs_unchanged=True,new_cache_hashes=new,completed_unix=time.time(),Test_access=False))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('export_failed.json',dict(stage=STAGE,message=str(e),type=type(e).__name__,traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
