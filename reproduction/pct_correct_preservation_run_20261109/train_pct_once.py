"""One fixed PCT-style correct-fit preservation run, 50 updates only."""
import os,sys,time,traceback,gc
from common import *
sys.dont_write_bytecode=True
import torch
from torch.nn import functional as F
from max_readout import MaxReadout
from pct_correct_protection import CorrectSampleProtection,FitTeacherRegistry
from single_label_metrics import evaluate
H=Path(__file__).resolve().parent;B=R/'ei_three_module_ablation_20261109_fp32';C=R/'ei_dsmil_patch_interface_20261108'
START=time.monotonic();STEP=0;MODEL=None;READ={}
def track(p,w=None):
 h=sha(p)
 if w:assert h==w,str(p)
 READ[str(p)]=h;return p
def read(p):return load(track(p))
def arr(p):return arrays(track(p))
class Data:
 def __init__(self,split):
  self.meta=arr(C/f'{split}_metadata.npz');self.cf=np.load(C/f'{split}_CFP_patches.npy',mmap_mode='r');self.oc=np.load(C/f'{split}_OCT_patches.npy',mmap_mode='r')
  assert self.cf.dtype==self.oc.dtype==np.float32 and self.cf.shape[1:]==self.oc.shape[1:]==(1024,768)
 def batch(self,idx):
  def t(x):return torch.from_numpy(np.array(x,dtype=np.float32,copy=True)).cuda()
  idx=np.asarray(idx);m=self.meta
  b=dict(CFP_patch=[t(self.cf[i]) for i in idx],OCT_patches=[[t(self.oc[j]) for j in range(m['offsets'][i],m['offsets'][i+1])] for i in idx],route=t(m['route'][idx]),baseline_logits=t(m['baseline_logits'][idx]))
  return b,torch.from_numpy(m['labels'][idx].copy()).long().cuda()
def prediction(model,data,idx,components=False):
 model.eval();out=[];ff=[];oo=[]
 with torch.inference_mode():
  for a in range(0,len(idx),8):
   batch,y=data.batch(idx[a:a+8]);z=model(batch);out.append(z.cpu().numpy())
   if components:
    fs=[];oscores=[]
    for j,(cfp,octs) in enumerate(zip(batch['CFP_patch'],batch['OCT_patches'])):
     f=model.branches[0](cfp).max(0).values;o=torch.stack([model.branches[1](x).max(0).values for x in octs]).mean(0);g=batch['route'][j];fs.append(g[0]*f);oscores.append(g[1]*o)
    f=torch.stack(fs);o=torch.stack(oscores);assert torch.equal(batch['baseline_logits']+(f+o),z);ff.append(f.cpu().numpy());oo.append(o.cpu().numpy())
 z=np.concatenate(out)
 return (z,np.concatenate(ff),np.concatenate(oo)) if components else z
def main():
 global STEP,MODEL
 save('started.json',dict(pid=os.getpid(),unix=time.time(),arm='PCT_CORRECT_ONLY_MAX',limit_updates=50))
 initialize();READ.update(check_payload());p=read(H/'protocol.json');split=read(H/'split_locked.json');schedule=read(H/'fixed_batch_schedule.json');reference=read(B/'completed.json')
 assert p['training']['lambda_protect']==.1 and p['training']['temperature']==1 and p['training']['updates']==50
 for path,w in read(H/'input_pins.json').items():track(path,w)
 fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices']);old=schedule['batches'];batches=[sum(old[i:i+4],[]) for i in range(0,200,4)]
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and len(batches)==50 and all(len(b)==32 and set(b)<=set(fit) for b in batches)
 train=Data('train');val=Data('val');assert train.meta['ids'][fit].tolist()==split['fit_ids'] and train.meta['ids'][hold].tolist()==split['holdout_ids']
 assert not set(train.meta['ids'])&set(val.meta['ids']) and np.bincount(train.meta['labels'][fit],minlength=4).tolist()==[124,15,115,234]
 teacher_fit=arr(B/'M110_fit488.npz');registry=FitTeacherRegistry(teacher_fit['ids'],teacher_fit['labels'],teacher_fit['logits'],split['fit_ids'])
 assert np.array_equal(teacher_fit['logits'],train.meta['baseline_logits'][fit]) and np.array_equal(teacher_fit['labels'],train.meta['labels'][fit])
 mask=teacher_fit['logits'].argmax(1)==teacher_fit['labels'];assert mask.sum()==449
 protect=CorrectSampleProtection(alpha=0,beta=1,temperature=1).cuda();assert sum(v.numel() for v in protect.parameters())==0
 selections=[('fit488',train,fit),('internal122',train,hold),('development79',val,np.arange(79))]
 # Reference replay does not train or alter the CE-only head.
 frozen=MaxReadout().cuda().eval().requires_grad_(False);cp=B/'M111_step0050.pt';track(cp,reference['arms']['M111']['sha256']);frozen.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['state_dict']);before=state(frozen)
 for tag,data,idx in selections:
  base=arr(B/f'M110_{tag}.npz');oldout=arr(B/f'M111_{tag}.npz')
  assert np.array_equal(data.meta['ids'][idx],base['ids']) and np.array_equal(base['ids'],oldout['ids']) and np.array_equal(data.meta['labels'][idx],base['labels'])
  assert np.array_equal(base['logits'],data.meta['baseline_logits'][idx]) and np.array_equal(prediction(frozen,data,idx),oldout['logits'])
 assert state(frozen)==before and all(v.grad is None for v in frozen.parameters());del frozen;gc.collect();torch.cuda.empty_cache()
 with torch.random.fork_rng(devices=[]):torch.manual_seed(0);MODEL=MaxReadout()
 assert sum(v.numel() for v in MODEL.parameters())==6152 and len(list(MODEL.parameters()))==4 and all(torch.count_nonzero(v)==0 for v in MODEL.parameters())
 initial=state(MODEL);assert initial==reference['arms']['M111']['initial'];MODEL.cuda()
 for tag,data,idx in selections:
  z=prediction(MODEL,data,idx);assert np.array_equal(z,data.meta['baseline_logits'][idx])
  with (H/f'PCT_{tag}_step0000.npz').open('xb') as f:np.savez_compressed(f,ids=data.meta['ids'][idx],labels=data.meta['labels'][idx],logits=z)
 save('preflight_passed.json',dict(parameters=6152,initial_state_sha256=initial,old_max_outputs_all689_exact=True,initial_logits_all689_exact=True,teacher_fit_correct=449,teacher_fit_wrong=39,protection_module_parameters=0,extra_optimizer_steps=0))
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda');opt=torch.optim.Adam(MODEL.parameters(),lr=.001,weight_decay=0);gradient_rows=[]
 with (H/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['step','total_loss','half_CE','protect_KL','weighted_protect','protected','unprotected','seconds']);w.writeheader()
  for STEP,idx in enumerate(batches,1):
   MODEL.train();batch,y=train.batch(idx);teacher=registry.batch(train.meta['ids'][idx].tolist(),y.cpu().numpy(),device='cuda');assert torch.equal(teacher,batch['baseline_logits']) and not teacher.requires_grad
   opt.zero_grad(set_to_none=True);z=MODEL(batch);ce=.5*F.cross_entropy(z,y,weight=weights);kd,detail=protect(z,teacher,y);loss=ce+.1*kd
   assert torch.isfinite(loss) and detail['weights'].shape==(32,) and not detail['weights'].requires_grad
   if STEP==1:assert torch.equal(z,teacher) and kd.detach()==0
   if STEP in [1,10,25,50]:
    params=list(MODEL.parameters());gce=torch.autograd.grad(ce,params,retain_graph=True);gkd=torch.autograd.grad(kd,params,retain_graph=True)
    a=torch.cat([v.flatten().double() for v in gce]);b=torch.cat([v.flatten().double() for v in gkd]);assert torch.isfinite(a).all() and torch.isfinite(b).all()
    cos=float(a@b/(a.norm()*b.norm())) if float(kd.detach())!=0 and b.norm()>0 and a.norm()>0 else None
    gradient_rows.append(dict(step=STEP,CE_grad_norm=float(a.norm()),raw_KL_grad_norm=float(b.norm()),weighted_KL_to_CE_ratio=float(.1*b.norm()/a.norm()),cosine=cos,zero_KL_expected_at_initialization=bool(STEP==1)))
   loss.backward();assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in MODEL.parameters());opt.step()
   w.writerow(dict(step=STEP,total_loss=float(loss.detach()),half_CE=float(ce.detach()),protect_KL=float(kd.detach()),weighted_protect=float(.1*kd.detach()),protected=int(detail['old_correct'].sum()),unprotected=int((~detail['old_correct']).sum()),seconds=time.monotonic()-START));f.flush()
   if STEP in [1,25,50]:print(json.dumps(dict(arm='PCT',step=STEP,loss=float(loss.detach()),CE=float(ce.detach()),KL=float(kd.detach()),seconds=time.monotonic()-START)),flush=True)
 opt.zero_grad(set_to_none=True);metrics=[];classes=[];cases=[]
 for tag,data,idx in selections:
  z,cfp,octs=prediction(MODEL,data,idx,components=True);y=data.meta['labels'][idx];ids=data.meta['ids'][idx];base=data.meta['baseline_logits'][idx];bp=base.argmax(1);pred=z.argmax(1);m=evaluate(z,y)['metrics']['softmax']
  with (H/f'PCT_{tag}_step0050.npz').open('xb') as f:np.savez_compressed(f,ids=ids,labels=y,logits=z,baseline_logits=base,CFP_increment=cfp,OCT_increment=octs,route=data.meta['route'][idx])
  save(f'PCT_{tag}_step0050.json',dict(metrics=m,N=len(idx),correct=int((pred==y).sum())))
  metrics.append(dict(split=tag,model='PCT_MAX_FIXED',N=len(idx),correct=int((pred==y).sum()),**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixed=int(((bp!=y)&(pred==y)).sum()),new_errors=int(((bp==y)&(pred!=y)).sum()),updates=50,parameters=6152))
  for c in range(4):classes.append(dict(split=tag,class_name=['no_amd','dry_amd','pcv','wet_amd'][c],N=m['class_support'][c],AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
  delta=cfp+octs
  for i,rid in enumerate(ids):cases.append(dict(split=tag,id=str(rid),label=int(y[i]),base_pred=int(bp[i]),PCT_pred=int(pred[i]),fixed=bool(bp[i]!=y[i] and pred[i]==y[i]),new_error=bool(bp[i]==y[i] and pred[i]!=y[i]),true_minus_wet_delta=float(delta[i,y[i]]-delta[i,3])))
 MODEL.cpu();final=state(MODEL);assert final!=initial and all(torch.isfinite(v).all() and v.grad is None for v in MODEL.parameters());out=H/'PCT_step0050.pt';assert not out.exists()
 torch.save(dict(state_dict=MODEL.state_dict(),step=50,parameters=6152,initial_state_sha256=initial,final_state_sha256=final,loss='0.5weightedCE+0.1correct_only_KL_T1'),out)
 csvsave('pct_metrics.csv',metrics);csvsave('pct_per_class.csv',classes);csvsave('pct_per_sample_changes.csv',cases);csvsave('gradient_statistics.csv',gradient_rows)
 assert all(sha(path)==w for path,w in READ.items())
 save('completed.json',dict(state='completed',seed=0,updates=50,presentations=1600,batch_size=32,parameters=6152,lambda_protect=.1,temperature=1,alpha=0,beta=1,checkpoint=out.name,checkpoint_sha256=sha(out),initial_state_sha256=initial,final_state_sha256=final,inputs=READ,inputs_unchanged=True,old_max_unchanged=True,only_fit_labels_define_protection=True,original_EI_loaded=False,extra_modules=False,Test=False,selection='Fixed50 endpoint; no best checkpoint search',elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),next='STOP; independently verify and report only',keep_server_on=True))
 print('COMPLETED_ONE_FIXED_PCT_RUN',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(step=STEP,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
