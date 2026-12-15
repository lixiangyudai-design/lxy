"""Synthetic algebra only, plus zero-coefficient identity on existing cached data."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
from kernel_core import EvidenceSolution,normalized_copy,kernel,solve_author_equation,readout
H=Path(__file__).resolve().parent;P=H.parent;START=time.monotonic();torch.set_num_threads(4)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
generator=torch.Generator().manual_seed(20261105);tests=[]
with torch.inference_mode():
 for dim in [768,1536]:
  s=torch.randn(610,dim,generator=generator,dtype=torch.float64);q=torch.randn(79,dim,generator=generator,dtype=torch.float64)
  y=F.one_hot(torch.arange(610)%4,num_classes=4).double();bs=torch.randn(610,4,generator=generator,dtype=torch.float64);bq=torch.randn(79,4,generator=generator,dtype=torch.float32)
  sol,data=solve_author_equation(s,y,bs,beta=1.,author_lambda=.5);out=readout(sol,q,bq);a=data['matrix'];r=data['residual'];c=sol.coefficients
  assert out.shape==(79,4) and out.dtype==bq.dtype and torch.isfinite(out).all() and not c.requires_grad
  factor,info=torch.linalg.cholesky_ex(a);assert int(info)==0
  cc=torch.cholesky_solve(r,factor);error=float((cc-c).abs().max());relative_residual=float(torch.linalg.vector_norm(a@c-r)/torch.linalg.vector_norm(r))
  assert relative_residual<1e-10 and error<1e-10 and torch.allclose(data['kernel'],data['kernel'].T,atol=1e-12,rtol=0)
  zero=EvidenceSolution(sol.support,torch.zeros_like(c),1.,.5);identity=readout(zero,q,bq);assert torch.equal(identity,bq)
  fit_zero,_=solve_author_equation(s,y,y,beta=1.,author_lambda=.5);assert torch.count_nonzero(fit_zero.coefficients)==0
  # Literal FP32 author equations, same synthetic inputs; report rather than hide precision differences.
  sn=normalized_copy(s).float();qn=normalized_copy(q).float();k32=torch.exp(-(1-sn@sn.T));a32=torch.eye(610)+k32/.5;coef32=torch.linalg.solve(a32,(y-bs).float());out32=bq+torch.exp(-(1-qn@sn.T))@coef32
  tests.append(dict(dim=dim,support_shape=list(s.shape),query_shape=list(q.shape),coefficients_shape=list(c.shape),score_shape=list(out.shape),dtype=str(out.dtype),device=str(out.device),linear_system_relative_residual=relative_residual,cholesky_solution_max_difference=error,condition_number=float(torch.linalg.cond(a)),zero_coefficients_identity_exact=True,zero_training_residual_gives_zero_coefficients=True,FP64_vs_literal_FP32_output_max_difference=float((out.double()-out32.double()).abs().max()),support_storage_bytes=sol.support.numel()*sol.support.element_size(),kernel_storage_bytes=data['kernel'].numel()*data['kernel'].element_size(),coefficients_storage_bytes=c.numel()*c.element_size(),classification_metrics='NOT_RUN',real_labels_used=False))
 # Scaling audit: author Eq14/code coefficient convention differs from conventional KRR Eq13 normal equations.
 k=torch.ones(1,1,dtype=torch.float64);r=torch.tensor([[1.,-1.]],dtype=torch.float64);lam=.5
 source=torch.linalg.solve(torch.eye(1,dtype=torch.float64)+k/lam,r);ridge=torch.linalg.solve(k+lam*torch.eye(1,dtype=torch.float64),r)
 assert torch.allclose(source,lam*ridge,atol=0,rtol=0)
 formula=dict(scope='Synthetic one-support algebra; no data fitting or parameter selection',author_lambda=lam,author_code_and_Eq14_coefficient=source.tolist(),standard_Eq13_KRR_normal_equation_coefficient=ridge.tolist(),author_equals_lambda_times_standard=True,interpretation='Keep author convention explicitly. Do not silently substitute conventional ridge coefficients or assume lambda has its usual effect. This checks the displayed equations, not author intent.',author_formula_changed=False)
 # Real data is used ONLY with manually zero coefficients; no target labels read for fitting.
 paths=dict(train=P/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz',val=P/'lmf_integration_zero_train_20261104/verified_download/paired_val_CLS.npz',base=P/'cmsa_frozen_ei_equivalence_20261105/server24498_payload/reference_live_outputs.npz')
 with np.load(paths['train'],allow_pickle=False) as tr,np.load(paths['val'],allow_pickle=False) as va,np.load(paths['base'],allow_pickle=False) as baseline:
  assert np.array_equal(va['ids'],baseline['ids'])
  sx=torch.from_numpy(np.concatenate([tr['cfp'],tr['oct_mean']],1));qx=torch.from_numpy(np.concatenate([va['cfp'],va['oct_mean']],1));base=torch.from_numpy(baseline['median'].copy());zero=EvidenceSolution(normalized_copy(sx),torch.zeros(610,4,dtype=torch.float64),1.,.5)
  before={n:sha(p) for n,p in paths.items()};same=readout(zero,qx,base);assert torch.equal(same,base) and same.dtype==base.dtype and all(sha(p)==before[n] for n,p in paths.items())
  real_zero=dict(records=79,support_records=610,dimension=1536,max_logit_difference=float((same-base).abs().max()),all_original_logits_exact=True,real_coefficients_fitted=False,validation_labels_used=False,classification_metrics=False,input_SHA=before)
save('kernel_probe.json',dict(state='SYNTHETIC_CORE_PASS',torch=torch.__version__,tests=tests,real_zero_identity=real_zero,formula_convention=formula,optimizer_instances=0,backward=0,real_data_fitting=0,seconds=time.monotonic()-START,next='No real-data solve or parameter search authorized by this interface probe'))
print(json.dumps(dict(state='PASS',dimensions=[x['dim'] for x in tests],zero_identity=real_zero['max_logit_difference'],formula_convention_difference=True,seconds=time.monotonic()-START)))
