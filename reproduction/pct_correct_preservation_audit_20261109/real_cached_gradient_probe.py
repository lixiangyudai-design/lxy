"""One fit-only cached batch, autograd.grad only, never creates an optimizer."""
from pathlib import Path
import os,sys,time,json,hashlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
from pct_correct_protection import CorrectSampleProtection
from max_readout import MaxReadout
from common import sha,state
H=Path(__file__).resolve().parent;R=H.parent;B=R/'ei_three_module_ablation_20261109_fp32';C=R/'ei_dsmil_patch_interface_20261108';READ={};START=time.monotonic()
def track(p,w=None):
 h=sha(p)
 if w:assert h==w,str(p)
 READ[str(p)]=h;return p
def load(p):return json.loads(track(p).read_text())
def arr(p):
 track(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def norm(grads):return torch.cat([g.detach().flatten().double() for g in grads])
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 for p in H.glob('*.py'):track(p)
 split=load(B/'split_locked.json');schedule=load(B/'fixed_batch_schedule.json');done=load(B/'completed.json');pins=load(B/'cache_pins.json')
 for p,w in pins.items():
  if Path(p).parent==C and Path(p).name.startswith('train_'):track(p,w)
 fit_t=arr(B/'M110_fit488.npz');fit_s=arr(B/'M111_fit488.npz');ix=sum(schedule['batches'][:4],[]);assert len(ix)==32 and set(ix)<=set(split['fit_indices'])
 lookup={g:i for i,g in enumerate(split['fit_indices'])};local=[lookup[g] for g in ix]
 with np.load(C/'train_metadata.npz',allow_pickle=False) as zz:
  # Intentionally do not access the full610 label array.
  ids=zz['ids'];offset=zz['offsets'];routes=zz['route']
 assert ids[ix].tolist()==fit_t['ids'][local].tolist() and np.array_equal(fit_t['ids'],fit_s['ids']) and np.array_equal(fit_t['labels'],fit_s['labels'])
 cf=np.load(C/'train_CFP_patches.npy',mmap_mode='r');oc=np.load(C/'train_OCT_patches.npy',mmap_mode='r')
 def tensor(a):return torch.from_numpy(np.array(a,copy=True)).float().cuda().requires_grad_()
 teacher=tensor(fit_t['logits'][local]);route=tensor(routes[ix]);yy=torch.from_numpy(fit_t['labels'][local].copy()).long().cuda()
 batch=dict(CFP_patch=[tensor(cf[i]) for i in ix],OCT_patches=[[tensor(oc[j]) for j in range(offset[i],offset[i+1])] for i in ix],route=route,baseline_logits=teacher)
 unit=CorrectSampleProtection(alpha=0,beta=1,temperature=1);weights=1/torch.tensor([124,15,115,234],dtype=torch.float32,device='cuda')
 zero=MaxReadout().cuda().eval();zero_before=state(zero);z=zero(batch);assert torch.equal(z,teacher)
 lp0,_=unit(z,teacher,yy);lc0=.5*F.cross_entropy(z,yy,weight=weights)
 p0=norm(torch.autograd.grad(lp0,list(zero.parameters()),retain_graph=True));c0=norm(torch.autograd.grad(lc0,list(zero.parameters())))
 assert lp0.detach()==0 and torch.isfinite(p0).all() and torch.isfinite(c0).all() and c0.norm()>0
 assert float(p0.norm()/c0.norm())<1e-4 and state(zero)==zero_before
 model=MaxReadout().cuda().eval();cp=B/'M111_step0050.pt';track(cp,done['arms']['M111']['sha256']);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['state_dict'],strict=True);before=state(model)
 z=model(batch);assert np.array_equal(z.detach().cpu().numpy(),fit_s['logits'][local])
 lp,d=unit(z,teacher,yy);lc=.5*F.cross_entropy(z,yy,weight=weights);params=list(model.parameters());other=[teacher,route]+batch['CFP_patch']+[v for bag in batch['OCT_patches'] for v in bag]
 gp=torch.autograd.grad(lp,params+other,allow_unused=True,retain_graph=True);gc=torch.autograd.grad(lc,params)
 assert all(g is not None and torch.isfinite(g).all() for g in gp[:4]) and all(g is None for g in gp[4:])
 a=norm(gp[:4]);b=norm(gc);assert a.norm()>0 and b.norm()>0 and state(model)==before
 assert all(p.grad is None for p in model.parameters()) and all(p.grad is None for p in zero.parameters())
 assert all(sha(p)==w for p,w in READ.items())
 result=dict(state='PASS_REAL_CACHED_GRADIENT_ONLY',fit_records_in_batch=32,protected=int(d['old_correct'].sum()),unprotected=int((~d['old_correct']).sum()),labels_source='Only fit488 NPZ labels; full610metadata label array not accessed',source_checkpoint='Existing CE-only M111 copied into isolated module, original checkpoint untouched',zero_initial_logits_exact=True,zero_KL=float(lp0.detach()),zero_KL_parameter_grad_norm=float(p0.norm()),zero_CE_parameter_grad_norm=float(c0.norm()),zero_KL_to_CE_grad_ratio=float(p0.norm()/c0.norm()),trained_state_logits_exact=True,PCT_parameter_grad_norm=float(a.norm()),CE_parameter_grad_norm=float(b.norm()),cosine=float((a@b)/(a.norm()*b.norm())),per_parameter_PCT_grad_norms={n:float(g.norm()) for (n,v),g in zip(model.named_parameters(),gp[:4])},teacher_route_patch_gradients_None=True,stored_parameters_unchanged=True,original_EI_model_loaded=False,optimizer_instances=0,optimizer_steps=0,parameter_updates=0,Test=False,audit_only_coefficients=dict(alpha=0,beta=1,temperature=1,training_lambda='UNSET'),seconds=time.monotonic()-START,inputs=READ,inputs_unchanged=True,server_keep_on=True)
 with (H/'真实缓存参数梯度预检.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(json.dumps({k:v for k,v in result.items() if k!='inputs'}),flush=True)
if __name__=='__main__':main()
