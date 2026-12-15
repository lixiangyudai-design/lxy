"""CPU-only loss/interface/gradient audit; zero optimizer steps by design."""
from pathlib import Path
import sys,json,csv,hashlib,time,datetime,ast
import numpy as np
import torch
from torch.nn import functional as F
from pct_correct_protection import CorrectSampleProtection,FitTeacherRegistry
H=Path(__file__).resolve().parent;R=H.parent;B=R/'ei_three_module_ablation_20261109_fp32'/'verified_download'
sys.path.insert(0,str(R/'ei_three_module_ablation_20261109_fp32'))
from max_readout import MaxReadout
from common import state
START=time.monotonic();READ={};TESTS=[]
def sha(p):
 w=hashlib.sha256(Path(p).read_bytes()).hexdigest();READ[str(p)]=w;return w
def load(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def test(name,fn):
 result=fn();TESTS.append(dict(name=name,status='PASS',detail=result));return result
def rejected(fn):
 try:fn()
 except ValueError:return True
 raise AssertionError('Invalid input was not rejected')
def main():
 torch.set_num_threads(4)
 for p in H.glob('*.py'):sha(p)
 teacher=arr(B/'M110_fit488.npz');student=arr(B/'M111_fit488.npz');split=load(R/'ei_three_module_ablation_20261109_fp32'/'split_locked.json');sched=load(R/'ei_three_module_ablation_20261109_fp32'/'fixed_batch_schedule.json')
 old_manifest=load(B/'remote_result_manifest.json')
 for n in ['M110_fit488.npz','M111_fit488.npz']:assert sha(B/n)==old_manifest[n]
 origin=R/'module3_negative_flip_methods_review_20261109';manifest=load(origin/'source_manifest.json')
 author=origin/'PCT_0_REFERENCE_ONLY.py';want=next(r['sha256'] for r in manifest if r['file']==author.name);assert sha(author)==want
 assert np.array_equal(teacher['ids'],student['ids']) and np.array_equal(teacher['labels'],student['labels']) and teacher['ids'].tolist()==split['fit_ids']
 assert len(teacher['ids'])==488 and not set(split['fit_ids'])&set(split['holdout_ids'])
 reg=FitTeacherRegistry(teacher['ids'],teacher['labels'],teacher['logits'],split['fit_ids'])
 y=teacher['labels'];correct=teacher['logits'].argmax(1)==y
 assert np.bincount(y,minlength=4).tolist()==[124,15,115,234]
 audit_config=dict(alpha=0.,beta=1.,temperature=1.)
 save('audit_scope.json',dict(mode='CPU audit only, no training or optimizer',audit_only_coefficients=audit_config,coefficients_not_training_config=True,teacher='Frozen firsttwo modules z0',student='z0+existing6152max readout; mean not advanced',only_real_labels_read='488 fit records',holdout_labels_read=False,development79_labels_read=False,Test=False,optimizer_instances=0,parameter_updates=0,new_modules_other_than_PCT=False))
 unit=CorrectSampleProtection(**audit_config)
 def broadcast():
  losses=torch.tensor([1.,3.]);w=torch.tensor([1.,6.]);bad=(losses*w[:,None]).mean();good=(losses*w).mean()
  assert bad==7 and good==9.5
  return dict(original_risk_shape=[2,2],correct_shape=[2],wrong=float(bad),correct=float(good))
 test('Author weighting broadcast reproduced in isolated arithmetic',broadcast)
 def manual():
  old=torch.tensor([[2.,0.,-1.,.5],[0.,2.,.2,-.5]],dtype=torch.float64,requires_grad=True)
  new=torch.tensor([[.5,.1,.4,-.2],[1.,0.,.3,.1]],dtype=torch.float64,requires_grad=True);labels=torch.tensor([0,0])
  obj=CorrectSampleProtection(alpha=1.,beta=5.,temperature=2.);loss,d=obj(new,old,labels)
  logold=F.log_softmax(old.detach()/2,1);lognew=F.log_softmax(new/2,1);per=(logold.exp()*(logold-lognew)).sum(1)*4
  expected=(per*torch.tensor([6.,1.],dtype=torch.float64)).mean();assert torch.allclose(loss,expected,rtol=0,atol=1e-13)
  gn,go=torch.autograd.grad(loss,[new,old],allow_unused=True);assert go is None and torch.isfinite(gn).all()
  return dict(per_sample_shape=list(d['per_sample_kl'].shape),weights_shape=list(d['weights'].shape),loss=float(loss.detach()),teacher_gradient_None=True)
 test('Manual forward and teacher detach',manual)
 def mask():
  old=torch.tensor([[3.,0.,0.,0.],[0.,3.,0.,0.]],dtype=torch.float64,requires_grad=True);z=torch.zeros(2,4,dtype=torch.float64,requires_grad=True);labels=torch.tensor([0,0])
  loss,d=unit(z,old,labels);g,t=torch.autograd.grad(loss,[z,old],allow_unused=True);assert d['old_correct'].tolist()==[True,False] and torch.count_nonzero(g[1])==0 and g[0].norm()>0 and t is None
  return dict(correct_training_row_nonzero=True,old_wrong_row_protection_gradient_zero=True)
 test('Correct-only mask protects no old-wrong rows',mask)
 def empty():
  old=torch.tensor([[3.,0.,0.,0.]],dtype=torch.float64);z=torch.zeros(1,4,dtype=torch.float64,requires_grad=True)
  loss,d=unit(z,old,torch.tensor([1]));g=torch.autograd.grad(loss,z)[0];assert loss==0 and torch.count_nonzero(g)==0
  return dict(batch_size=1,protected=0,loss=0.,gradient_zero=True)
 test('No protected samples and B1 connected zero',empty)
 def invariance():
  t=torch.tensor([[3.,0.,-1.,1.],[0.,2.,.3,-1.],[0.,1.,3.,0.]],dtype=torch.float64);s=t+torch.tensor([[0.,.2,-.1,.4],[.2,0.,-.1,.4],[.4,.1,0.,-.2]],dtype=torch.float64);labels=torch.tensor([0,1,2]);obj=CorrectSampleProtection(alpha=.3,beta=.7,temperature=2.)
  a,_=obj(s,t,labels);order=torch.tensor([2,0,1]);b,_=obj(s[order],t[order],labels[order]);c,_=obj(s+torch.tensor([2.,-5.,3.])[:,None],t+torch.tensor([-7.,3.,1.])[:,None],labels)
  assert abs(float(a-b))<1e-13 and abs(float(a-c))<1e-13
  return dict(permutation=True,separate_row_shift_invariance=True,coefficient_values='Numeric coverage only, not hyperparameter experiments')
 test('Permutation and shift invariance',invariance)
 def finite():
  old=torch.tensor([[10000.,-10000.,5000.,-5000.]],dtype=torch.float32);new=(-old).requires_grad_();loss,d=unit(new,old,torch.tensor([0]));g=torch.autograd.grad(loss,new)[0];assert torch.isfinite(loss) and torch.isfinite(g).all()
  return dict(large_logits_finite=True,FP32_loss=float(loss.detach()))
 test('FP32 large-logit stability',finite)
 def identity():
  old=torch.tensor([[2.,1.,-.5,.1],[0.,3.,.2,-1.]],dtype=torch.float64,requires_grad=True);z=old.detach().clone().requires_grad_();loss,d=unit(z,old,torch.tensor([0,1]));g,t=torch.autograd.grad(loss,[z,old],allow_unused=True)
  assert loss==0 and g.norm()<1e-12 and t is None
  return dict(initial_loss=0.,gradient_norm=float(g.norm()),interpretation='KL has no meaningful force at exact zero residual; not a disconnected path')
 test('Zero residual identity and expected zero KL gradient',identity)
 def gradcheck():
  t=torch.tensor([[2.,1.,-.5,.1],[0.,3.,.2,-1.]],dtype=torch.float64);z=(t+torch.tensor([[.2,-.1,0.,.1],[-.1,.2,.3,.1]],dtype=torch.float64)).requires_grad_();labels=torch.tensor([0,1])
  assert torch.autograd.gradcheck(lambda a:unit(a,t,labels)[0],(z,),eps=1e-6,atol=1e-5,rtol=1e-3)
  return dict(finite_difference='PASS')
 test('Finite-difference gradient check',gradcheck)
 def guards():
  assert rejected(lambda:unit(torch.zeros(2,4),torch.zeros(2,4),torch.zeros(2,1,dtype=torch.long)))
  assert rejected(lambda:CorrectSampleProtection(alpha=-1,beta=1,temperature=1))
  assert rejected(lambda:reg.batch(['__outside_fit__'],[0]))
  assert rejected(lambda:reg.batch([str(teacher['ids'][0])],[(int(y[0])+1)%4]))
  return dict(invalid_shape_rejected=True,nonfit_ID_rejected=True,wrong_label_order_rejected=True)
 test('Shape and locked fit-only registry guards',guards)
 coverage=[]
 names=['no_amd','dry_amd','pcv','wet_amd']
 for c in range(4):
  mask=y==c;coverage.append(dict(class_name=names[c],N=int(mask.sum()),teacher_correct=int((mask&correct).sum()),teacher_wrong=int((mask&~correct).sum())))
 assert correct.sum()==449
 csvsave('训练保护掩码覆盖.csv',coverage)
 batches=[sum(sched['batches'][i:i+4],[]) for i in range(0,200,4)];global_to_local={int(g):i for i,g in enumerate(split['fit_indices'])};batchrows=[]
 for step,batch in enumerate(batches,1):
  assert len(batch)==32 and all(g in global_to_local for g in batch)
  ix=np.array([global_to_local[g] for g in batch]);batchrows.append(dict(step=step,B=32,protected=int(correct[ix].sum()),unprotected=int((~correct[ix]).sum()),**{names[c]+'_presentations':int((y[ix]==c).sum()) for c in range(4)},**{names[c]+'_protected':int(((y[ix]==c)&correct[ix]).sum()) for c in range(4)}))
 csvsave('固定批次保护覆盖.csv',batchrows)
 weights=1/torch.tensor([124,15,115,234],dtype=torch.float32);grads=[]
 for label,ix in [('fit488',np.arange(488)),('first_fixed_batch32',np.array([global_to_local[g] for g in batches[0]]))]:
  ids=teacher['ids'][ix].tolist();yy=torch.from_numpy(y[ix].copy()).long();t=reg.batch(ids,y[ix]);s=torch.from_numpy(student['logits'][ix].copy()).requires_grad_()
  lp,details=unit(s,t,yy);lc=.5*F.cross_entropy(s,yy,weight=weights);gp=torch.autograd.grad(lp,s,retain_graph=True)[0];gc=torch.autograd.grad(lc,s)[0]
  assert gp.norm()>0 and torch.isfinite(gp).all() and torch.isfinite(gc).all() and torch.count_nonzero(gp[~details['old_correct']])==0
  cosine=float((gp.double().flatten()@gc.double().flatten())/(gp.double().norm()*gc.double().norm()))
  grads.append(dict(scope=label,B=len(ix),protected=int(details['old_correct'].sum()),unprotected=int((~details['old_correct']).sum()),half_CE=float(lc.detach()),protection_KL=float(lp.detach()),CE_logit_gradient_norm=float(gc.norm()),PCT_logit_gradient_norm=float(gp.norm()),raw_norm_ratio=float(gp.norm()/gc.norm()),cosine=cosine,audit_temperature=1.,audit_alpha=0.,audit_beta=1.,qualification='Existing CE-trained logits as differentiable leaves; not a PCT-trained model; no training lambda chosen'))
 csvsave('真实训练分数梯度诊断.csv',grads)
 # Verify exact real implementation path with synthetic full-sized Patch bags.
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(37);model=MaxReadout();before=state(model)
  fs=[torch.randn(1024,768,requires_grad=True) for _ in range(2)];oo=[[torch.randn(1024,768,requires_grad=True)] for _ in range(2)]
  route=torch.tensor([[.2,.8],[.3,.7]],requires_grad=True)
  target=torch.from_numpy(teacher['logits'][:2].copy()).requires_grad_();labels=torch.from_numpy(y[:2].copy()).long();batch=dict(CFP_patch=fs,OCT_patches=oo,route=route,baseline_logits=target)
  z=model(batch);assert torch.equal(z,target)
  lp0,_=unit(z,target,labels);assert lp0.detach()==0
  params=dict(model.named_parameters());probe={n:v+torch.linspace(-.002,.002,v.numel()).reshape(v.shape) for n,v in params.items()}
  zprobe=torch.func.functional_call(model,probe,(batch,));lp,_=unit(zprobe,target,labels);lc=.5*F.cross_entropy(zprobe,labels,weight=weights)
  inputs=list(model.parameters())+[target,route]+fs+[x for bag in oo for x in bag]
  g=torch.autograd.grad(lp,inputs,retain_graph=True,allow_unused=True);c=torch.autograd.grad(lc,list(model.parameters()),allow_unused=True)
  assert all(v is not None and torch.isfinite(v).all() for v in g[:4]) and sum(float(v.square().sum()) for v in g[:4])>0
  assert all(v is None for v in g[4:]) and state(model)==before and all(v.grad is None for v in model.parameters())
  a=torch.cat([v.flatten().double() for v in g[:4]]);b=torch.cat([v.flatten().double() for v in c]);assert b.norm()>0
  head=dict(parameters=6152,synthetic_full_patch_shapes=[[1024,768],[1024,768]],initial_logits_exact=True,initial_KL=float(lp0.detach()),nonzero_shadow_loss=float(lp.detach()),PCT_parameter_grad_norm=float(a.norm()),CE_parameter_grad_norm=float(b.norm()),cosine=float((a@b)/(a.norm()*b.norm())),all_four_parameter_gradients_finite=True,teacher_route_feature_gradients_None=True,stored_model_state_unchanged=True,optimizer_instances=0,parameter_updates=0,method='functional_call with fixed analytic parameter offsets; module parameters stay zero, no mutation/no optimizer',qualification='Synthetic Patch inputs; real cached Patch-to-parameter gradient test NOT_RUN locally')
 save('合成读出头梯度核验.json',head)
 for p,w in READ.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==w,p
 save('numerical_and_gradient_tests.json',dict(state='PASS',tests=TESTS,teacher_correct_fit=int(correct.sum()),teacher_wrong_fit=int((~correct).sum()),elapsed_seconds=time.monotonic()-START,device='cpu',torch=torch.__version__,optimizer_instances=0,parameter_updates=0))
 csvsave('输入文件SHA256.csv',[dict(path=p,sha256=w) for p,w in READ.items()])
 print(json.dumps(dict(state='AUDIT_PASS',tests=len(TESTS),protected=int(correct.sum()),unprotected=int((~correct).sum()),real_logit_gradients=grads,synthetic_head=head),ensure_ascii=True))
if __name__=='__main__':main()
