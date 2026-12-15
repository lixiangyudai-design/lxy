"""Frozen raw Patch export and isolated CPU DSMIL forward checks only."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback,subprocess,gc
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
import torch
from torch.utils.data import DataLoader,Subset
from cache_engine import ReplayEngine,exact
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
def patches(tokens):
 assert tokens.shape[1:]==(1030,768),tuple(tokens.shape)
 x=tokens[:,5:1029].float().cpu().numpy()
 assert np.isfinite(x).all(),'Non-finite raw Patch'
 return x
def memmap(name,shape):
 p=H/name
 assert not p.exists(),str(p)
 return np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=shape)
def main():
 global STAGE
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Frozen EI full raw Patch export and isolated CPU DSMIL; original mean+median kept',updates=0))
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied; do not retry'
 p=read(H/'protocol.json')
 import shutil
 assert shutil.disk_usage(H).free>p['raw_payload_bytes']+2*1024**3,'Insufficient disk; do not delete or retry'
 for path,want in read(H/'input_manifest.json').items():assert sha(path)==want,path;READS[path]=want
 for n,want in read(H/'payload_SHA256.json').items():assert sha(H/n)==want,n;READS[str(H/n)]=want
 from reproduce import seed_all
 from data import build_dataloader
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 cfg=read(p['configuration']);q=read(p['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=5*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval();model.requires_grad_(False)
 bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert bundle['base_checkpoint_sha256']==q['base_checkpoint_sha256']
 model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
 before=state(model);assert before==p['original_model_state'];engine=ReplayEngine(model,None)
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 paired={s:arr(p['paired_'+s]) for s in ['train','val']}
 baseline={s:arr(p['reference_'+s]) for s in ['train','val']}
 tids={r for r,_ in train.dataset.lst};vids={r for r,_ in val.dataset.lst}
 assert len(tids)==610 and len(vids)==79 and not tids&vids
 index={}
 for i,(rid,_) in enumerate(train.dataset.lst):index.setdefault(rid,i)
 assert set(paired['train']['ids'])==tids
 unique=DataLoader(Subset(train.dataset,[index[str(r)] for r in paired['train']['ids']]),batch_size=8,shuffle=False,num_workers=0)
 outputs={};torch.cuda.reset_peak_memory_stats()
 try:
  with torch.inference_mode():
   for split,loader in [('val',val),('train',unique)]:
    STAGE='baseline_and_raw_'+split;cache=paired[split];N=len(cache['ids']);views=int(sum(cache['candidate_counts']))
    cf=memmap(f'{split}_CFP_patches.npy',(N,1024,768));oc=memmap(f'{split}_OCT_patches.npy',(views,1024,768))
    ids_all=[];ys=[];counts=[];zs=[];means=[];cs=[];oscores=[];gs=[];sv=[];offset=[0];pos=0;all_paths=[]
    for ids,xs,y in loader:
     source=val if split=='val' else train;rows,paths,_=engine.capture(source,ids,xs)
     hf=rows[0]['clsF'];ho=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(pp))]).mean(0) for j,pp in enumerate(paths)])
     stop=pos+len(ids)
     assert list(ids)==cache['ids'][pos:stop].tolist() and np.array_equal(y.numpy(),cache['labels'][pos:stop])
     assert np.array_equal(hf.float().cpu().numpy(),cache['cfp'][pos:stop]) and np.array_equal(ho.float().cpu().numpy(),cache['oct_mean'][pos:stop]),'CLS mismatch'
     cf[pos:stop]=patches(rows[0]['normF'])
     pp=[patches(r['normO']) for r in rows]
     for j,group in enumerate(paths):
      n=len(group);oc[offset[-1]:offset[-1]+n]=np.stack([pp[k][j] for k in range(n)])
      all_paths.extend(group);offset.append(offset[-1]+n)
     r=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO'])
     bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(group))]) for j,group in enumerate(paths)]
     corrected=engine.median(r['OCT'],bags)
     final=(torch.stack([r['CFP'].float(),corrected],1)*r['route'].unsqueeze(-1)).sum(1)
     exact(final,engine.teacher(rows,paths),'Unchanged mean+centered median baseline')
     ids_all+=list(ids);ys+=y.tolist();counts+=list(map(len,paths));zs.append(final.float().cpu().numpy());means.append(r['mean'].float().cpu().numpy());cs.append(r['CFP'].float().cpu().numpy());oscores.append(r['OCT'].float().cpu().numpy());gs.append(r['route'].float().cpu().numpy())
     for b in bags:sv.extend(b.cpu().numpy())
     pos=stop
     if pos%80==0 or pos==N:print(json.dumps(dict(stage=STAGE,records=pos,views=offset[-1],seconds=time.monotonic()-START)),flush=True)
    cf.flush();oc.flush();del cf,oc
    result=dict(ids=np.array(ids_all),labels=np.array(ys),counts=np.array(counts),offsets=np.array(offset),baseline_logits=np.concatenate(zs),native_mean_logits=np.concatenate(means),CFP_logits=np.concatenate(cs),OCT_mean_logits=np.concatenate(oscores),route=np.concatenate(gs),native_per_view_OCT_logits=np.array(sv,dtype=np.float32))
    for k in result:assert np.array_equal(result[k],baseline[split][k]),'Baseline mismatch:'+split+'/'+k
    assert offset[-1]==views and np.array_equal(np.diff(offset),cache['candidate_counts'])
    result['OCT_paths']=np.array(all_paths)
    with (H/f'{split}_metadata.npz').open('xb') as f:np.savez_compressed(f,**result)
    outputs[split]=dict(records=N,views=views,baseline_all_arrays_exact=True,metadata=f'{split}_metadata.npz',CFP=f'{split}_CFP_patches.npy',OCT=f'{split}_OCT_patches.npy',patch_shape=[1024,768],dtype='float32',source_computation='native eval BF16 post-final-norm; lossless float32 storage')
   after=state(model);assert before==after
   assert all(v.grad is None for v in model.parameters()) and all(not m.training for m in model.modules())
  peak=torch.cuda.max_memory_reserved();engine.close();del engine,model,proc,bundle;gc.collect();torch.cuda.empty_cache()
  STAGE='isolated_DSMIL_CPU_forward'
  import dsmil
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(0);candidate=dsmil.MILNet(dsmil.FCLayer(768,4),dsmil.BClassifier(768,4)).cpu().eval().requires_grad_(False)
  assert sum(x.numel() for x in candidate.parameters())==130312
  cbefore=state(candidate);tests=[]
  with torch.inference_mode():
   for n in [1,7,1024]:
    x=torch.arange(n*768,dtype=torch.float32).reshape(n,768)/(n*768)
    out=candidate(x);ins,z,A,B=out
    assert ins.shape==(n,4) and z.shape==(1,4) and A.shape==(n,4) and B.shape==(1,4,768)
    assert all(torch.isfinite(t).all() for t in out) and torch.allclose(A.sum(0),torch.ones(4),rtol=0,atol=1e-6)
    diff=float((candidate(x.flip(0))[1]-z).abs().max())
    assert torch.allclose(candidate(x.flip(0))[1],z,rtol=1e-5,atol=1e-6)
    if n==1:assert torch.equal(A,torch.ones_like(A)) and torch.equal(B[0],x.expand(4,-1))
    tests.append(dict(kind='synthetic',instances=n,finite=True,attention_sum_error=float((A.sum(0)-1).abs().max()),permutation_max_logit_error=diff,shapes=[list(t.shape) for t in out]))
   for split in ['val','train']:
    m=arr(H/f'{split}_metadata.npz');cf=np.load(H/f'{split}_CFP_patches.npy',mmap_mode='r');oc=np.load(H/f'{split}_OCT_patches.npy',mmap_mode='r')
    selected=[int(np.flatnonzero(m['counts']==k)[0]) for k in sorted(set(m['counts'].tolist()))]
    for i in selected:
     # Selection is by candidate count and original order only, never label or prediction.
     for modality,view,patch in [('CFP',None,cf[i])]+[('OCT',int(k),oc[k]) for k in range(m['offsets'][i],m['offsets'][i+1])]:
      x=torch.from_numpy(np.array(patch,copy=True));out=candidate(x)
      assert out[0].shape==(1024,4) and out[1].shape==(1,4) and out[2].shape==(1024,4) and out[3].shape==(1,4,768)
      assert all(torch.isfinite(t).all() for t in out)
      err=float((out[2].sum(0)-1).abs().max());assert err<=1e-6
      repeat=candidate(x);assert all(torch.equal(a,b) for a,b in zip(out,repeat))
      tests.append(dict(kind='real_patch',split=split,index=i,id=str(m['ids'][i]),candidate_count=int(m['counts'][i]),modality=modality,view_index=view,attention_sum_error=err,repeat_exact=True,finite=True,shapes=[list(t.shape) for t in out]))
  assert cbefore==state(candidate) and all(v.grad is None for v in candidate.parameters())
  assert all(sha(k)==v for k,v in READS.items())
  save('frozen_state.json',dict(before=before,after=after,all_original_parameters_buffers_unchanged=True,all_original_grad_None=True,all_original_eval=True,candidate_state_unchanged=True,original_mean_median_route_untouched=True))
  save('interface_probe.json',dict(status='FORWARD_INTERFACE_PASS_ONLY',device='cpu',dtype='float32',candidate_parameters=sum(x.numel() for x in candidate.parameters()),tests=tests,candidate_in_final_prediction=False,classification_metrics='NOT_RUN',gradient_test='NOT_RUN',candidate_training='NOT_RUN',baseline_identity_all_records=True,not_proven=['accuracy benefit','learned critical instances','baseline-equivalent candidate output','clinical lesion localization','independent generalization']))
  STAGE='hash_exports';hashes={}
  for split,out in outputs.items():
   for k in ['metadata','CFP','OCT']:hashes[out[k]]=sha(H/out[k])
  save('completed.json',dict(state='completed',outputs=outputs,export_SHA256=hashes,all79_and610_baseline_exact=True,old_state_unchanged=True,parameter_updates=0,backward_calls=0,optimizer_instances=0,Test_access=False,classification_metrics=0,peak_GPU_reserved_bytes=peak,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),inputs=READS,training_decision='NOT_AUTHORIZED; STOP_WAIT_USER',keep_server_on=True))
  print('COMPLETED_FROZEN_EXPORT_AND_ISOLATED_FORWARD_ONLY',flush=True)
 finally:
  if 'engine' in locals():engine.close()
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,seconds=time.monotonic()-START,next='STOP_NO_RETRY'));raise
