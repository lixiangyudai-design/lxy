"""One independently trained mean head; only pooling differs from pinned max."""
import os,sys,time,traceback,gc
from common import *
sys.dont_write_bytecode=True
import torch
from torch.nn import functional as F
from mean_readout import MeanReadout
from max_readout import MaxReadout
from single_label_metrics import evaluate
START=time.monotonic();STEP=0;MODEL=None;READ={}
B=R/'ei_three_module_ablation_20261109_fp32';C=R/'ei_dsmil_patch_interface_20261108'
def track(p,w=None):
 h=sha(p)
 if w:assert h==w,str(p)
 READ[str(p)]=h;return p
def read(p):return load(track(p))
def arr(p):return arrays(track(p))
class Data:
 def __init__(self,split):
  self.meta=arr(C/(split+'_metadata.npz'));self.cf=np.load(C/(split+'_CFP_patches.npy'),mmap_mode='r');self.oc=np.load(C/(split+'_OCT_patches.npy'),mmap_mode='r')
  assert self.cf.dtype==self.oc.dtype==np.float32 and self.cf.shape[1:]==self.oc.shape[1:]==(1024,768)
 def batch(self,idx):
  def t(x):return torch.from_numpy(np.array(x,dtype=np.float32,copy=True)).cuda()
  m=self.meta;idx=np.asarray(idx)
  return dict(CFP_patch=[t(self.cf[i]) for i in idx],OCT_patches=[[t(self.oc[j]) for j in range(m['offsets'][i],m['offsets'][i+1])] for i in idx],route=t(m['route'][idx]),baseline_logits=t(m['baseline_logits'][idx])),torch.from_numpy(m['labels'][idx].copy()).cuda().long()
def predictions(model,data,idx,mode,components=False):
 model.eval();out=[];fs=[];oscores=[]
 with torch.inference_mode():
  for a in range(0,len(idx),8):
   batch,y=data.batch(idx[a:a+8]);z=model(batch);out.append(z.cpu().numpy())
   if components:
    fpart=[];opart=[]
    for j,(cfp,octs) in enumerate(zip(batch['CFP_patch'],batch['OCT_patches'])):
     f=model.branches[0](cfp).mean(0);o=torch.stack([model.branches[1](x).mean(0) for x in octs]).mean(0);g=batch['route'][j]
     fpart.append(g[0]*f);opart.append(g[1]*o)
    f=torch.stack(fpart);o=torch.stack(opart)
    assert torch.equal(batch['baseline_logits']+(f+o),z)
    fs.append(f.cpu().numpy());oscores.append(o.cpu().numpy())
 out=np.concatenate(out)
 return (out,np.concatenate(fs),np.concatenate(oscores)) if components else out
def main():
 global STEP,MODEL
 save('started.json',dict(pid=os.getpid(),unix=time.time(),updates_limit=50,arm='INDEPENDENT_MEAN',scope='Fixed same6152param50x32 CE readout comparison only'))
 initialize();READ.update(check_payload());protocol=read(H/'protocol.json');split=read(H/'split_locked.json');schedule=read(H/'fixed_batch_schedule.json');done=read(B/'completed.json')
 for p,w in read(H/'input_pins.json').items():track(p,w)
 fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices']);old=schedule['batches'];batches=[sum(old[i:i+4],[]) for i in range(0,200,4)]
 assert len(batches)==50 and all(len(b)==32 and set(b)<=set(fit) for b in batches) and sum(batches,[])==sum(old,[])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 train=Data('train');val=Data('val');assert train.meta['ids'][fit].tolist()==split['fit_ids'] and train.meta['ids'][hold].tolist()==split['holdout_ids']
 assert np.bincount(train.meta['labels'][fit],minlength=4).tolist()==[124,15,115,234]
 assert not set(train.meta['ids'])&set(val.meta['ids'])
 selectors=[('fit488',train,fit),('internal122',train,hold),('development79',val,np.arange(79))]
 # Frozen max reference: no optimizer, no re-training.
 ref=MaxReadout().eval().requires_grad_(False);ref.load_state_dict(torch.load(track(B/'M111_step0050.pt',done['arms']['M111']['sha256']),map_location='cpu',weights_only=True)['state_dict']);ref.cuda();ref_before=state(ref)
 for tag,data,idx in selectors:
  base=arr(B/f'M110_{tag}.npz');maxref=arr(B/f'M111_{tag}.npz');assert np.array_equal(data.meta['ids'][idx],base['ids']) and np.array_equal(base['ids'],maxref['ids']) and np.array_equal(data.meta['labels'][idx],base['labels'])
  assert np.array_equal(data.meta['baseline_logits'][idx],base['logits'])
  actual=predictions(ref,data,idx,'max');assert np.array_equal(actual,maxref['logits']),'Pinned max cache reproduction:'+tag
 assert state(ref)==ref_before and all(p.grad is None for p in ref.parameters())
 del ref;gc.collect();torch.cuda.empty_cache()
 with torch.random.fork_rng(devices=[]):torch.manual_seed(0);MODEL=MeanReadout()
 assert sum(p.numel() for p in MODEL.parameters())==6152 and len(list(MODEL.parameters()))==4 and all(torch.count_nonzero(p)==0 for p in MODEL.parameters())
 ih=state(MODEL);assert ih==done['arms']['M111']['initial'];MODEL.cuda()
 initial={}
 for tag,data,idx in selectors:
  z=predictions(MODEL,data,idx,'mean');assert np.array_equal(z,data.meta['baseline_logits'][idx]),'Mean zero initialization not exact:'+tag
  with (H/(f'MEAN_{tag}_step0000.npz')).open('xb') as f:np.savez_compressed(f,ids=data.meta['ids'][idx],labels=data.meta['labels'][idx],logits=z)
  initial[tag]=dict(N=len(idx),logits_exact=True)
 save('preflight_passed.json',dict(parameters=6152,parameter_tensors=4,initial_state_sha256=ih,identical_max_initialization=True,all689_zero_output_exact=True,all689_max_reference_exact=True,all_source_alignment_passed=True,original_model_not_loaded=True,checks=initial,extra_optimizer_updates=0))
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda');opt=torch.optim.Adam(MODEL.parameters(),lr=.001,weight_decay=0)
 with (H/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['step','loss','gradient_norm','seconds']);w.writeheader()
  for STEP,ids in enumerate(batches,1):
   MODEL.train();batch,y=train.batch(ids);opt.zero_grad(set_to_none=True);z=MODEL(batch);loss=.5*F.cross_entropy(z,y,weight=weights);assert torch.isfinite(loss)
   if STEP==1:assert torch.equal(z,batch['baseline_logits'])
   loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in MODEL.parameters())
   gn=float(torch.stack([p.grad.double().square().sum() for p in MODEL.parameters()]).sum().sqrt());assert gn>0
   opt.step();w.writerow(dict(step=STEP,loss=float(loss.detach()),gradient_norm=gn,seconds=time.monotonic()-START));f.flush()
   if STEP in [1,25,50]:print(json.dumps(dict(arm='MEAN',step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START)),flush=True)
 opt.zero_grad(set_to_none=True);metrics=[];classrows=[];cases=[]
 for tag,data,idx in selectors:
  z,cfp,octs=predictions(MODEL,data,idx,'mean',components=True);y=data.meta['labels'][idx];ids=data.meta['ids'][idx];baseline=data.meta['baseline_logits'][idx]
  m=evaluate(z,y)['metrics']['softmax'];basepred=baseline.argmax(1);pred=z.argmax(1)
  with (H/f'MEAN_{tag}_step0050.npz').open('xb') as f:np.savez_compressed(f,ids=ids,labels=y,logits=z,baseline_logits=baseline,CFP_increment=cfp,OCT_increment=octs,route=data.meta['route'][idx])
  save(f'MEAN_{tag}_step0050.json',dict(metrics=m,N=len(idx),correct=int((pred==y).sum()),fixed=int(((basepred!=y)&(pred==y)).sum()),new_errors=int(((basepred==y)&(pred!=y)).sum())))
  metrics.append(dict(split=tag,arm='INDEPENDENT_MEAN',N=len(idx),correct=int((pred==y).sum()),**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixed=int(((basepred!=y)&(pred==y)).sum()),new_errors=int(((basepred==y)&(pred!=y)).sum()),updates=50,parameters=6152))
  for c in range(4):classrows.append(dict(split=tag,class_name=['no_amd','dry_amd','pcv','wet_amd'][c],N=m['class_support'][c],AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
  for j,rid in enumerate(ids):cases.append(dict(split=tag,id=str(rid),label=int(y[j]),base_pred=int(basepred[j]),mean_pred=int(pred[j]),fixed=bool(basepred[j]!=y[j] and pred[j]==y[j]),new_error=bool(basepred[j]==y[j] and pred[j]!=y[j]),true_minus_wet_increment=float((cfp[j]+octs[j])[y[j]]-(cfp[j]+octs[j])[3])))
 MODEL.cpu();fh=state(MODEL);assert fh!=ih and all(torch.isfinite(p).all() and p.grad is None for p in MODEL.parameters())
 cp=H/'MEAN_step0050.pt';assert not cp.exists();torch.save(dict(state_dict=MODEL.state_dict(),step=50,parameters=6152,pooling='mean',initial_state_sha256=ih,final_state_sha256=fh),cp)
 csvsave('mean_metrics.csv',metrics);csvsave('mean_per_class.csv',classrows);csvsave('mean_per_sample_changes.csv',cases)
 assert all(sha(p)==w for p,w in READ.items())
 save('completed.json',dict(state='completed',seed=0,updates=50,batch_size=32,presentations=1600,parameters=6152,checkpoint=cp.name,checkpoint_sha256=sha(cp),initial_state_sha256=ih,final_state_sha256=fh,inputs=READ,inputs_unchanged=True,original_model_loaded=False,original_optimizer_updates=0,max_reference_optimized=False,all_max_outputs_exact=True,initial_outputs_exact=True,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),Test=False,selection='Fixed final50, no intermediate checkpoint selection',next='STOP; verification and report only',keep_server_on=True))
 print('COMPLETED_ONE_INDEPENDENT_MEAN_CONTROL',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(step=STEP,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
