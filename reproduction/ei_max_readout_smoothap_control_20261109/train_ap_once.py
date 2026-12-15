"""Matched CE32 versus OVR Smooth-AP32;50updates each,1600 presentations."""
from pathlib import Path
import os,time,json,csv,hashlib,traceback,subprocess,gc
import numpy as np
import torch
from torch.nn import functional as F
from max_readout import MaxReadout,ranking_loss
from smooth_ap_ovr import smooth_ap_loss
H=Path(__file__).resolve().parent;R=H.parent;START=time.monotonic();READ={};ARM=None;STEP=0;MODEL=None
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def track(p,w=None):
 h=sha(p)
 if w is not None:assert h==w,str(p)
 READ[str(p)]=h;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def csvwrite(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Cache:
 def __init__(self,mf,split):
  p=R/'ei_dsmil_patch_interface_20261108'
  for n in ['train_metadata.npz','train_CFP_patches.npy','train_OCT_patches.npy']:track(p/n,mf['raw_cache_hashes'][n])
  with np.load(p/'train_metadata.npz',allow_pickle=False) as z:self.meta={k:z[k].copy() for k in z.files}
  self.cf=np.load(p/'train_CFP_patches.npy',mmap_mode='r');self.oc=np.load(p/'train_OCT_patches.npy',mmap_mode='r')
  assert self.cf.shape==(610,1024,768) and self.oc.shape==(952,1024,768)
  for key in ['fit','holdout']:assert self.meta['ids'][split[key+'_indices']].tolist()==split[key+'_ids']
  assert np.bincount(self.meta['labels'][split['fit_indices']],minlength=4).tolist()==split['fit_class_counts']
 def batch(self,idx):
  m=self.meta;idx=np.asarray(idx,dtype=int)
  def t(x):return torch.from_numpy(np.array(x,copy=True)).cuda()
  b=dict(CFP_patch=[t(self.cf[i]) for i in idx],OCT_patches=[[t(self.oc[j]) for j in range(m['offsets'][i],m['offsets'][i+1])] for i in idx],route=t(m['route'][idx]),baseline_logits=t(m['baseline_logits'][idx]))
  return b,t(m['labels'][idx]).long()
def evaluate(model,data,idx,name,metric,weights):
 model.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(idx),8):
   b,y=data.batch(idx[i:i+8]);out.append(model(b).cpu().numpy())
 z=np.concatenate(out);ys=data.meta['labels'][idx];ids=data.meta['ids'][idx];m=metric(z,ys)['metrics']['softmax'];zz=torch.from_numpy(z).double();yy=torch.from_numpy(ys).long()
 m.update(correct=int((z.argmax(1)==ys).sum()),N=len(idx),CE=float(F.cross_entropy(zz,yy)),classweighted_CE=float(F.cross_entropy(zz,yy,weight=weights.cpu().double())),pairwise_loss=float(ranking_loss(zz,yy)[0]),smooth_AP_loss=float(smooth_ap_loss(zz,yy,.01)[0]))
 with (H/(name+'.npz')).open('xb') as f:np.savez_compressed(f,ids=ids,labels=ys,logits=z)
 save(name+'.json',m);return z,m
def main():
 global ARM,STEP,MODEL
 save('started.json',dict(pid=os.getpid(),unix=time.time(),script='train_ap_once.py',CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),scope='Two fixed50x32 cached max readouts; no original EI'))
 assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied'
 protocol=read(H/'protocol.json');mf=read(H/'source_manifest.json');split=read(H/'split_locked.json');schedule=read(H/'fixed_batch_schedule.json');pins=read(H/'reference_pins.json')
 assert protocol['updates_each']==50 and protocol['sample_presentations_each']==1600 and protocol['AP_weight']==.1 and protocol['tau']==.01
 for n,v in read(H/'payload_SHA256.json').items():track(H/n,v)
 for relative,want in pins.items():track(R/relative,want)
 assert sha(H/'max_readout.py')==sha(R/'ei_max_readout_ranking_control_20261109_env_fixed/max_readout.py')
 assert sha(H/'fixed_batch_schedule.json')=='f873608f9fe2637eca2e8f02798d457ab6c8be6b4a43b0429ab50be5fe30d698'
 torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 data=Cache(mf,split);fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices']);assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 old=schedule['batches'];assert len(old)==200 and all(len(b)==8 and set(b)<=set(fit) for b in old)
 batches=[sum(old[i:i+4],[]) for i in range(0,200,4)];assert len(batches)==50 and all(len(b)==32 for b in batches) and sum(batches,[])==sum(old,[])
 save('merged_schedule.json',dict(batches=batches,same_order_and_presentations=True,unique_fit_records=488,rank_classes_absent_counts=[sum(not any(data.meta['labels'][i]==c for i in b) for b in batches) for c in range(4)]))
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda');initial=None;results={};grads=[];coverage=[];states={}
 for tag,idx in [('fit',fit),('internal',hold)]:
  with (H/f'BASE_{tag}.npz').open('xb') as f:np.savez_compressed(f,ids=data.meta['ids'][idx],labels=data.meta['labels'][idx],logits=data.meta['baseline_logits'][idx])
 with (H/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['arm','step','loss','half_CE','half_SAP','eligible_classes','positive_counts','seconds']);writer.writeheader()
  for ARM in ['CE32','CE_SAP32']:
   STEP=0
   with torch.random.fork_rng(devices=[]):torch.manual_seed(0);MODEL=MaxReadout()
   assert sum(p.numel() for p in MODEL.parameters())==6152 and all(torch.count_nonzero(p)==0 for p in MODEL.parameters())
   ih=state(MODEL)
   if initial is None:initial=ih
   else:assert initial==ih
   MODEL.cuda();z0,m0=evaluate(MODEL,data,hold,ARM+'_step0000',__import__('single_label_metrics').evaluate,weights);assert np.array_equal(z0,data.meta['baseline_logits'][hold])
   MODEL.train();opt=torch.optim.Adam(MODEL.parameters(),lr=.001,weight_decay=0)
   for STEP,idx in enumerate(batches,1):
    b,y=data.batch(idx);opt.zero_grad(set_to_none=True);z=MODEL(b);ce=.5*F.cross_entropy(z,y,weight=weights);sap,counts=smooth_ap_loss(z,y,.01);ap=.5*sap;assert 0<=float(sap.detach())<=1
    loss=ce if ARM=='CE32' else ce+.1*ap;assert torch.isfinite(loss)
    if STEP==1:
     assert torch.equal(z,b['baseline_logits']);params=list(MODEL.parameters());gc1=torch.autograd.grad(ce,params,retain_graph=True);ga=torch.autograd.grad(ap,params,retain_graph=True)
     a=torch.cat([g.flatten().double() for g in gc1]);d=torch.cat([g.flatten().double() for g in ga]);assert torch.isfinite(a).all() and torch.isfinite(d).all() and a.norm()>0 and d.norm()>0
     grads.append(dict(arm=ARM,step=STEP,CE_grad_norm=float(a.norm()),SAP_grad_norm=float(d.norm()),cosine=float(torch.dot(a,d)/(a.norm()*d.norm())),weighted_SAP_vs_CE_norm_ratio=float(.1*d.norm()/a.norm())))
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in MODEL.parameters());opt.step()
    writer.writerow(dict(arm=ARM,step=STEP,loss=float(loss.detach()),half_CE=float(ce.detach()),half_SAP=float(ap.detach()),eligible_classes=len(counts),positive_counts=json.dumps(counts),seconds=time.monotonic()-START));f.flush()
    coverage.append(dict(arm=ARM,step=STEP,**{f'class{c}_n':int((y==c).sum()) for c in range(4)},eligible_classes=len(counts),duplicate_presentations=len(idx)-len(set(idx))))
    if STEP in [1,10,20,30,40,50]:print(json.dumps(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START)),flush=True)
   opt.zero_grad(set_to_none=True);_,mh=evaluate(MODEL,data,hold,ARM+'_step0050',__import__('single_label_metrics').evaluate,weights);_,mt=evaluate(MODEL,data,fit,ARM+'_fit_step0050',__import__('single_label_metrics').evaluate,weights)
   MODEL.cpu();final=state(MODEL);states[ARM]=final;cp=H/(ARM+'_checkpoint0050.pt');assert not cp.exists();torch.save(dict(state_dict=MODEL.state_dict(),arm=ARM,step=50,initial_sha256=initial,final_sha256=final),cp)
   save(ARM+'_completed.json',dict(state='completed',updates=50,presentations=1600,parameters=6152,checkpoint=cp.name,sha256=sha(cp),initial_sha256=initial,final_sha256=final))
   results[ARM]=dict(internal=mh,fit=mt);del opt;MODEL=None;gc.collect();torch.cuda.empty_cache()
 csvwrite('first_step_gradients.csv',grads);csvwrite('training_coverage.csv',coverage);assert all(sha(p)==v for p,v in READ.items())
 save('completed.json',dict(state='completed',seed=0,updates={'CE32':50,'CE_SAP32':50},presentations_each=1600,parameters_each=6152,results=results,initial_sha256=initial,final_state_sha256=states,input_sha256=READ,inputs_unchanged=True,model_unchanged_from_prior_max=True,CE_old200_not_claimed_equal=True,original_EI_loaded=False,no79=True,no_Test=True,search=False,extensions=False,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),next='STOP; independent verification and report only',keep_server_on=True))
 print('COMPLETED_FIXED_SMOOTH_AP_CONTROL',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  if MODEL is not None and not (H/'failure_state.pt').exists():torch.save(dict(state_dict=MODEL.cpu().state_dict(),arm=ARM,last_attempted_step=STEP),H/'failure_state.pt')
  save('failed.json',dict(state='failed',arm=ARM,last_attempted_step=STEP,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
