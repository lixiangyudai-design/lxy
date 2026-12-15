"""Fixed 2^3 frozen-stage ablation; four independent 50-step readout fits."""
import os,sys,time,gc,traceback
from common import *
sys.dont_write_bytecode=True
import torch
from torch.nn import functional as F
from max_readout import MaxReadout
from single_label_metrics import evaluate
START=time.monotonic();ARM=None;STEP=0
class Data:
 def __init__(self,on,split):
  folder=R/'ei_dsmil_patch_interface_20261108' if on else H
  prefix='' if on else 'off_'
  self.meta=arrays(folder/f'{prefix}{split}_metadata.npz')
  self.cf=np.load(folder/f'{prefix}{split}_CFP_patches.npy',mmap_mode='r');self.oc=np.load(folder/f'{prefix}{split}_OCT_patches.npy',mmap_mode='r')
 def batch(self,idx,median):
  def t(x):return torch.from_numpy(np.array(x,dtype=np.float32,copy=True)).cuda()
  m=self.meta;idx=np.asarray(idx,dtype=int)
  return dict(CFP_patch=[t(self.cf[i]) for i in idx],OCT_patches=[[t(self.oc[j]) for j in range(m['offsets'][i],m['offsets'][i+1])] for i in idx],route=t(m['route'][idx]),baseline_logits=t(m['baseline_logits' if median else 'native_mean_logits'][idx])),torch.from_numpy(m['labels'][idx].copy()).cuda().long()
def prediction(model,data,idx,median):
 if model is None:return data.meta['baseline_logits' if median else 'native_mean_logits'][idx].copy()
 model.eval();out=[]
 with torch.inference_mode():
  for a in range(0,len(idx),8):b,y=data.batch(idx[a:a+8],median);out.append(model(b).cpu().numpy())
 return np.concatenate(out)
def main():
 global ARM,STEP
 save('train_started.json',dict(pid=os.getpid(),unix=time.time(),budget='4x50 updates, no tuning, fixed endpoints'))
 inputs=check_payload();initialize();p=load(H/'protocol.json');prior=R/'ei_max_readout_smoothap_control_20261109'
 exp=load(H/'export_completed.json');assert exp['state']=='completed' and exp['inputs_unchanged']
 pins={**load(H/'cache_pins.json'),**exp['new_cache_hashes']}
 for path,w in pins.items():assert sha(path)==w,path
 inputs.update(pins)
 split=load(H/'split_locked.json');schedule=load(H/'fixed_batch_schedule.json');old=schedule['batches'];batches=[sum(old[i:i+4],[]) for i in range(0,200,4)]
 assert len(batches)==50 and all(len(b)==32 for b in batches)
 fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda');models={};summaries=[];classrows=[];sample=[]
 for m1 in [1,0]:
  train=Data(m1,'train');val=Data(m1,'val');mt=train.meta
  assert mt['ids'][fit].tolist()==split['fit_ids'] and mt['ids'][hold].tolist()==split['holdout_ids']
  assert not set(mt['ids'])&set(val.meta['ids'])
  if m1==1:reference=mt
  else:
   for k in ['ids','labels','counts','offsets','OCT_paths']:assert np.array_equal(mt[k],reference[k]),k
  for m2 in [1,0]:
   for m3 in [0,1]:
    ARM=f'M{m1}{m2}{m3}';STEP=0;model=None
    if m3:
     with torch.random.fork_rng(devices=[]):torch.manual_seed(0);model=MaxReadout()
     assert sum(v.numel() for v in model.parameters())==6152 and all(torch.count_nonzero(v)==0 for v in model.parameters())
     init=state(model);model.cuda()
     z=prediction(model,train,hold,m2);assert np.array_equal(z,mt['baseline_logits' if m2 else 'native_mean_logits'][hold])
     opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0)
     with (H/(ARM+'_loss.csv')).open('x',encoding='utf-8',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=['arm','step','loss','gradient_norm','seconds']);writer.writeheader()
      for STEP,ids in enumerate(batches,1):
       assert set(ids)<=set(fit)
       model.train();b,y=train.batch(ids,m2);opt.zero_grad(set_to_none=True);z=model(b);loss=.5*F.cross_entropy(z,y,weight=weights)
       assert torch.isfinite(loss);loss.backward()
       assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
       gn=float(torch.stack([v.grad.double().square().sum() for v in model.parameters()]).sum().sqrt());assert gn>0
       opt.step();writer.writerow(dict(arm=ARM,step=STEP,loss=float(loss.detach()),gradient_norm=gn,seconds=time.monotonic()-START));f.flush()
       if STEP in [1,25,50]:print(json.dumps(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START)),flush=True)
     opt.zero_grad(set_to_none=True);model.cpu();final=state(model)
     cp=H/(ARM+'_step0050.pt');assert not cp.exists();torch.save(dict(state_dict=model.state_dict(),step=50,arm=ARM,initial_state_sha256=init,final_state_sha256=final),cp)
     if ARM=='M111':
      oldcp=torch.load(prior/'CE32_checkpoint0050.pt',map_location='cpu',weights_only=True)
      assert set(oldcp['state_dict'])==set(model.state_dict()) and all(torch.equal(v,oldcp['state_dict'][k]) for k,v in model.state_dict().items()),'CE32 exact checkpoint reproduction failed'
     models[ARM]=dict(updates=50,checkpoint=cp.name,sha256=sha(cp),parameters=6152,initial=init,final=final);model.cuda()
    else:models[ARM]=dict(updates=0,parameters=0)
    for tag,data,idx in [('fit488',train,fit),('internal122',train,hold),('development79',val,np.arange(79))]:
     z=prediction(model,data,idx,m2);labels=data.meta['labels'][idx];ids=data.meta['ids'][idx]
     if ARM=='M111' and tag=='internal122':
      oldout=arrays(prior/'CE32_step0050.npz');assert np.array_equal(ids,oldout['ids']) and np.array_equal(labels,oldout['labels']) and np.array_equal(z,oldout['logits']),'CE32 output reproduction'
     metrics=evaluate(z,labels)['metrics']['softmax'];correct=int((z.argmax(1)==labels).sum())
     with (H/(ARM+'_'+tag+'.npz')).open('xb') as f:np.savez_compressed(f,ids=ids,labels=labels,logits=z)
     save(ARM+'_'+tag+'.json',dict(metrics=metrics,correct=correct,N=len(idx),M1=m1,M2=m2,M3=m3))
     summaries.append(dict(split=tag,arm=ARM,MSRA=m1,robust_readout=m2,patch_max=m3,N=len(idx),correct=correct,**{k:metrics[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},updates=50 if m3 else 0,trainable_parameters=6152 if m3 else 0))
     for c in range(4):classrows.append(dict(split=tag,arm=ARM,class_name=['no_amd','dry_amd','pcv','wet_amd'][c],N=metrics['class_support'][c],AP=100*metrics['class_AP'][c],AUC=100*metrics['class_AUC'][c],Precision=100*metrics['class_precision'][c],Recall=100*metrics['recall'][c],F1=100*metrics['class_F1'][c],confusion_row=json.dumps(metrics['confusion_matrix'][c])))
     a=z.astype(np.float64);pr=np.exp(a-a.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True)
     for j,rid in enumerate(ids):sample.append(dict(split=tag,arm=ARM,id=str(rid),label=int(labels[j]),pred=int(z[j].argmax()),correct=int(z[j].argmax()==labels[j]),**{f'logit_{c}':float(z[j,c]) for c in range(4)},**{f'prob_{c}':float(pr[j,c]) for c in range(4)}))
    if model is not None:del model,opt;gc.collect();torch.cuda.empty_cache()
   print('COMPLETED_PAIR_M%d%d'%(m1,m2),flush=True)
  del train,val;gc.collect()
 csvsave('comparison_metrics.csv',summaries);csvsave('per_class_metrics.csv',classrows);csvsave('per_sample_predictions.csv',sample)
 assert sum(x['updates'] for x in models.values())==200 and len(models)==8
 for path,w in inputs.items():assert sha(path)==w,path
 save('completed.json',dict(state='completed',arms=models,total_new_updates=200,seed=0,inputs=inputs,inputs_unchanged=True,backbone_optimized=False,CE32_checkpoint_and_internal_output_exact=True,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),Test_access=False,selection='Fixed 50th endpoint, no validation selection',next='STOP experiments; independently verify and report',keep_server_on=True))
 print('COMPLETED_EIGHT_ARM_FIXED_FACTORIAL',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('train_failed.json',dict(arm=ARM,step=STEP,message=str(e),type=type(e).__name__,traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
