"""Same frozen per-image bags and threshold; CPU forward only, no training."""
from pathlib import Path
import json,csv,time,sys,importlib.util,hashlib
import numpy as np
import torch
from precision_safe_dsmil import precision_safe_class
H=Path(__file__).resolve().parent;OLD=H.parent/'ei_dsmil_patch_interface_20261108';start=time.monotonic()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def main():
 d=read(H/'diagnosis_result.json');assert d['first_failure_reproduced'] and d['max_ref64_cast32_error']<=1e-6
 assert d['max_original_error_sum_fp64']>1e-6
 for p,w in d['source_hashes_before_after'].items():assert sha(p)==w,p
 spec=importlib.util.spec_from_file_location('pinned_author_dsmil',OLD/'dsmil.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 torch.set_num_threads(4)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(0);original=m.MILNet(m.FCLayer(768,4),m.BClassifier(768,4)).cpu().eval().requires_grad_(False)
  fixed=m.MILNet(m.FCLayer(768,4),precision_safe_class(m.BClassifier)(768,4)).cpu().eval().requires_grad_(False)
 fixed.load_state_dict(original.state_dict(),strict=True)
 assert state(fixed)==state(original) and sum(x.numel() for x in fixed.parameters())==130312
 before=state(fixed);rows=[]
 def check(x,info):
  out=fixed(x);ins,z,A,B=out
  assert ins.shape==(len(x),4) and z.shape==(1,4) and A.shape==(len(x),4) and B.shape==(1,4,768)
  assert all(torch.isfinite(t).all() for t in out)
  err=float((A.sum(0)-1).abs().max());assert err<=1e-6,dict(info,normalization_error=err)
  again=fixed(x);assert all(torch.equal(a,b) for a,b in zip(out,again))
  old=original(x);assert torch.equal(ins,old[0])
  Q=fixed.b_classifier.q(x);_,idx=torch.sort(ins,0,descending=True);critical=fixed.b_classifier.q(x[idx[0]])
  scores=(Q@critical.T)/torch.sqrt(torch.tensor(Q.shape[1],dtype=torch.float32))
  reference=torch.softmax(scores.double(),dim=0).float();assert torch.equal(reference,A)
  # Store only numerical errors and shapes, no classification predictions or metrics.
  row=dict(**info,instances=len(x),error=err,repeat_exact=True,finite=True,reference_attention_exact=True,instance_scores_exact=True,original_to_fixed_max_attention_change=float((A-old[2]).abs().max()),original_to_fixed_max_bag_logit_change=float((z-old[1]).abs().max()))
  if info['kind']=='synthetic':
   reverse=fixed(x.flip(0));perm=float((reverse[1]-z).abs().max())
   assert torch.allclose(reverse[1],z,rtol=1e-5,atol=1e-6)
   row['permutation_error']=perm
   if len(x)==1:assert torch.equal(A,torch.ones_like(A)) and torch.equal(B[0],x.expand(4,-1))
  else:row['permutation_error']=None
  rows.append(row)
 with torch.inference_mode():
  for n in [1,7,1024]:check(torch.arange(n*768,dtype=torch.float32).reshape(n,768)/(n*768),dict(kind='synthetic',split='',index=-1,record_id='',modality='',view_index=-1,candidate_count=-1))
  for split in ['val','train']:
   meta=np.load(OLD/f'{split}_metadata.npz',allow_pickle=False);cf=np.load(OLD/f'{split}_CFP_patches.npy',mmap_mode='r');oc=np.load(OLD/f'{split}_OCT_patches.npy',mmap_mode='r')
   for i in [int(np.flatnonzero(meta['counts']==k)[0]) for k in sorted(set(meta['counts'].tolist()))]:
    for mod,v,patch in [('CFP',-1,cf[i])]+[('OCT',int(k),oc[k]) for k in range(meta['offsets'][i],meta['offsets'][i+1])]:
     check(torch.from_numpy(np.array(patch,copy=True)),dict(kind='real',split=split,index=i,record_id=str(meta['ids'][i]),modality=mod,view_index=v,candidate_count=int(meta['counts'][i])))
 assert state(fixed)==before==state(original) and all(v.grad is None for v in fixed.parameters())
 for p,w in d['source_hashes_before_after'].items():assert sha(p)==w,p
 with (H/'precision_fix_cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save('precision_fix_result.json',dict(status='ISOLATED_FP32_INPUT_FORWARD_INTERFACE_PASS',real_cases=sum(r['kind']=='real' for r in rows),synthetic_cases=3,normalization_threshold=1e-6,max_attention_sum_error=max(r['error'] for r in rows),all_reference_attention_exact=True,all_repeated_forwards_exact=True,all_instance_scores_unchanged=True,parameter_count=130312,parameters_identical_to_author=True,parameters_and_buffers_unchanged=True,trainable_parameters_during_probe=0,max_original_to_fixed_bag_logit_difference=max(r['original_to_fixed_max_bag_logit_change'] for r in rows),scope='CPU FP32 isolated per-image bags only; no original EI rerun or integration',EI_forward_calls=0,backward_calls=0,updates=0,optimizer_instances=0,classification_metrics=0,Test_access=False,elapsed_seconds=time.monotonic()-start,original_author_failed_check_preserved=True,new_files_only=True,training='NOT_RUN',unverified=['GPU/BF16','gradients','trained efficacy','candidate integrated baseline equivalence','clinical/independent generalization']))
 print(json.dumps(read(H/'precision_fix_result.json')))
if __name__=='__main__':
 try:main()
 except Exception as e:
  import traceback
  save('precision_fix_failed.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
