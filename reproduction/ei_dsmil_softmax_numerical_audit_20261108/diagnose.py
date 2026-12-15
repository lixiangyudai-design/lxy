"""CPU-only diagnosis of unchanged DSMIL Softmax; no EI, labels, training or GPU."""
from pathlib import Path
import sys,os,json,csv,hashlib,time,importlib.util,traceback
import numpy as np
import torch
H=Path(__file__).resolve().parent
OLD=H.parent/'ei_dsmil_patch_interface_20261108'
START=time.monotonic();READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8'))
def state(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def vector(x):return [float(t) for t in x.tolist()]
def main():
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Reproduce and locate attention normalization failure on existing cached Patch only; CPU'))
 p=read(H/'protocol.json');prior=read(OLD/'failed.json');assert prior['stage']=='isolated_DSMIL_CPU_forward'
 expected=read(OLD/'export_SHA256.json')
 for name,want in expected.items():
  file=OLD/name;assert sha(file)==want,name;READS[str(file)]=want
 author=OLD/'dsmil.py';READS[str(author)]=sha(author);assert READS[str(author)]==p['author_sha256']
 spec=importlib.util.spec_from_file_location('pinned_dsmil',author);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 torch.set_num_threads(4)
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(0);model=module.MILNet(module.FCLayer(768,4),module.BClassifier(768,4)).cpu().eval().requires_grad_(False)
 assert sum(x.numel() for x in model.parameters())==130312
 before=state(model);rows=[];first=None
 with torch.inference_mode():
  # Reproduce original synthetic execution order; it uses no randomness.
  for n in [1,7,1024]:
   x=torch.arange(n*768,dtype=torch.float32).reshape(n,768)/(n*768);out=model(x);model(x.flip(0));model(x.flip(0))
  for split in ['val','train']:
   m=np.load(OLD/f'{split}_metadata.npz',allow_pickle=False)
   cf=np.load(OLD/f'{split}_CFP_patches.npy',mmap_mode='r');oc=np.load(OLD/f'{split}_OCT_patches.npy',mmap_mode='r')
   selected=[int(np.flatnonzero(m['counts']==k)[0]) for k in sorted(set(m['counts'].tolist()))]
   for i in selected:
    bags=[('CFP',None,cf[i])]+[('OCT',int(k),oc[k]) for k in range(m['offsets'][i],m['offsets'][i+1])]
    for modality,view,patch in bags:
     x=torch.from_numpy(np.array(patch,copy=True));ins,z,A,B=model(x)
     assert ins.shape==(1024,4) and z.shape==(1,4) and A.shape==(1024,4) and B.shape==(1,4,768)
     assert all(torch.isfinite(v).all() for v in [ins,z,A,B])
     bc=model.b_classifier;Q=bc.q(x);_,idx=torch.sort(ins,0,descending=True);qm=bc.q(torch.index_select(x,0,idx[0]))
     scores=torch.mm(Q,qm.T)/torch.sqrt(torch.tensor(Q.shape[1],dtype=torch.float32))
     original=torch.softmax(scores,dim=0);assert torch.equal(A,original)
     ref64=torch.softmax(scores.double(),dim=0)
     refcast=ref64.float()
     # Mathematically identical layout control; no weights or source changes.
     transposed=torch.softmax(scores.T.contiguous(),dim=1).T
     sum32=A.sum(0);sum64=A.double().sum(0)
     err=float((sum32-1).abs().max());e64=float((sum64-1).abs().max())
     row=dict(order=len(rows),split=split,index=i,record_id=str(m['ids'][i]),candidate_count=int(m['counts'][i]),modality=modality,view_index=view,original_mass_fp32=vector(sum32),original_mass_fp64=vector(sum64),original_error_fp32=err,original_error_fp64=e64,original_pass_1e6=err<=1e-6,ref64_error=float((ref64.sum(0)-1).abs().max()),ref64_cast32_error=float((refcast.sum(0)-1).abs().max()),transpose_fp32_error=float((transposed.sum(0)-1).abs().max()),original_vs_ref64_max_abs=float((A.double()-ref64).abs().max()),original_vs_ref64_column_L1_max=float((A.double()-ref64).abs().sum(0).max()),score_min=float(scores.min()),score_max=float(scores.max()),finite=True,author_reconstruction_exact=True)
     if first is None and err>1e-6:
      first=row.copy()
      with (H/'first_failure_attention.npz').open('xb') as f:np.savez_compressed(f,scores_fp32=scores.numpy(),author_attention_fp32=A.numpy(),same_scores_softmax_fp64=ref64.numpy(),softmax_fp64_cast_fp32=refcast.numpy(),layout_control_fp32=transposed.numpy())
      save('first_failure.json',first)
     rows.append(row)
   print(json.dumps(dict(stage='diagnose',split=split,cases=len(rows),violations=sum(not r['original_pass_1e6'] for r in rows))),flush=True)
 assert before==state(model) and all(v.grad is None for v in model.parameters())
 assert all(sha(k)==v for k,v in READS.items())
 with (H/'case_numerical_diagnostics.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(state='diagnosis_completed',cases=len(rows),original_violation_cases=sum(not r['original_pass_1e6'] for r in rows),first_failure_reproduced=first is not None,first_failure=first,all_finite=True,max_original_error_fp32=max(r['original_error_fp32'] for r in rows),max_original_error_sum_fp64=max(r['original_error_fp64'] for r in rows),max_ref64_error=max(r['ref64_error'] for r in rows),max_ref64_cast32_error=max(r['ref64_cast32_error'] for r in rows),max_layout_control_fp32_error=max(r['transpose_fp32_error'] for r in rows),original_parameters_unchanged=True,parameters=130312,trainable_parameters_during_probe=0,threshold_unchanged=1e-6,torch_version=torch.__version__,threads=torch.get_num_threads(),device='cpu',gradient_enabled=False,updates=0,optimizer_instances=0,EI_forward_calls=0,classification_metrics=0,Test=False,source_hashes_before_after=READS,elapsed_seconds=time.monotonic()-START,next='Stop diagnosis; any precision fix requires independent record, no training')
 save('diagnosis_result.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['source_hashes_before_after','first_failure']}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('diagnosis_failed.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,next='STOP_NO_RETRY'));raise
