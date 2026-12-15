"""Two fixed max-only cached-feature objectives; strict historical CE gate."""
from pathlib import Path
import os,time,json,csv,hashlib,traceback,subprocess,gc
import numpy as np
import torch
from max_readout import MaxReadout,objectives,ranking_loss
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
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Cache:
 def __init__(self,mf,split):
  p=R/'ei_dsmil_patch_interface_20261108'
  for n in ['train_metadata.npz','train_CFP_patches.npy','train_OCT_patches.npy']:track(p/n,mf['raw_cache_hashes'][n])
  with np.load(p/'train_metadata.npz',allow_pickle=False) as z:self.meta={k:z[k].copy() for k in z.files}
  self.cf=np.load(p/'train_CFP_patches.npy',mmap_mode='r');self.oc=np.load(p/'train_OCT_patches.npy',mmap_mode='r')
  assert self.cf.shape==(610,1024,768) and self.oc.shape==(952,1024,768)
  for key in ['fit','holdout']:
   idx=split[key+'_indices'];assert self.meta['ids'][idx].tolist()==split[key+'_ids']
  assert np.bincount(self.meta['labels'][split['fit_indices']],minlength=4).tolist()==split['fit_class_counts']
 def batch(self,idx):
  m=self.meta;idx=np.asarray(idx,dtype=int)
  def t(x):return torch.from_numpy(np.array(x,copy=True)).cuda()
  b=dict(CFP_patch=[t(self.cf[i]) for i in idx],OCT_patches=[[t(self.oc[j]) for j in range(m['offsets'][i],m['offsets'][i+1])] for i in idx],route=t(m['route'][idx]),baseline_logits=t(m['baseline_logits'][idx]))
  return b,t(m['labels'][idx]).long()
def evaluate(model,data,idx,name,evaluate_metrics,weights):
 model.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(idx),8):
   batch,y=data.batch(idx[i:i+8]);out.append(model(batch).cpu().numpy())
 z=np.concatenate(out);ys=data.meta['labels'][idx];ids=data.meta['ids'][idx];m=evaluate_metrics(z,ys)['metrics']['softmax']
 zz=torch.from_numpy(z).double();yy=torch.from_numpy(ys).long();m.update(correct=int((z.argmax(1)==ys).sum()),N=len(idx),CE=float(torch.nn.functional.cross_entropy(zz,yy)),classweighted_CE=float(torch.nn.functional.cross_entropy(zz,yy,weight=weights.cpu().double())),ranking_loss=float(ranking_loss(zz,yy)[0]))
 with (H/(name+'.npz')).open('xb') as f:np.savez_compressed(f,ids=ids,labels=ys,logits=z)
 save(name+'.json',m);return z,m
def main():
 global ARM,STEP,MODEL
 save('started.json',dict(pid=os.getpid(),unix=time.time(),script='train_once.py',scope='Two fixed max6152 readouts, no original EI forward'))
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied'
 protocol=read(H/'protocol.json');mf=read(H/'source_manifest.json');split=read(H/'split_locked.json');schedule=read(H/'fixed_batch_schedule.json');pins=read(H/'reference_pins.json')
 assert protocol['updates_each']==200 and protocol['ranking_weight']==.1 and protocol['parameters']==6152
 for n,h in read(H/'payload_SHA256.json').items():track(H/n,h)
 assert sha(H/'fixed_batch_schedule.json')=='f873608f9fe2637eca2e8f02798d457ab6c8be6b4a43b0429ab50be5fe30d698'
 for relative,want in pins.items():track(R/relative,want)
 old=R/'ei_dsmil_factor_controls_20261109/UNIFORM_checkpoint0200.pt';bundle=torch.load(old,map_location='cpu',weights_only=True);assert bundle['mode']=='UNIFORM' and bundle['step']==200
 old_state=bundle['state_dict'];expected={f'branches.{i}.{k}':old_state[f'branches.{i}.instance.fc.0.{k}'] for i in range(2) for k in ['weight','bias']}
 with np.load(R/'ei_patch_dual_stream_ablation_20261109/branch_increments.npz',allow_pickle=False) as z:expected_ids=z['ids'];expected_y=z['labels'];expected_z=z['baseline_logits']+z['delta_max']
 import single_label_metrics
 torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 data=Cache(mf,split);fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices']);assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert np.array_equal(expected_ids,data.meta['ids'][hold]) and np.array_equal(expected_y,data.meta['labels'][hold])
 assert len(schedule['batches'])==200 and all(len(b)==8 and set(b)<=set(fit) for b in schedule['batches'])
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda');initial=None;results={};gradrows=[];coverage=[];states={}
 # Fit baseline comes directly from frozen existing scores, no unnecessary model replay.
 for tag,idx in [('fit',fit),('internal',hold)]:
  with (H/f'BASE_{tag}.npz').open('xb') as f:np.savez_compressed(f,ids=data.meta['ids'][idx],labels=data.meta['labels'][idx],logits=data.meta['baseline_logits'][idx])
 with (H/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['arm','step','loss','half_CE','half_rank','eligible_classes','pairs','seconds']);writer.writeheader()
  for ARM in ['CE','CE_RANK']:
   STEP=0
   with torch.random.fork_rng(devices=[]):torch.manual_seed(0);MODEL=MaxReadout()
   assert sum(p.numel() for p in MODEL.parameters())==6152 and all(torch.count_nonzero(p)==0 for p in MODEL.parameters())
   ih=state(MODEL)
   if initial is None:initial=ih
   else:assert initial==ih
   MODEL.cuda();z0,m0=evaluate(MODEL,data,hold,ARM+'_step0000',single_label_metrics.evaluate,weights);assert np.array_equal(z0,data.meta['baseline_logits'][hold])
   MODEL.train();opt=torch.optim.Adam(MODEL.parameters(),lr=.001,weight_decay=0)
   for STEP,idx in enumerate(schedule['batches'],1):
    b,y=data.batch(idx);opt.zero_grad(set_to_none=True);z=MODEL(b);ce,rank,counts=objectives(z,y,weights)
    loss=ce if ARM=='CE' else ce+.1*rank;assert torch.isfinite(loss)
    if STEP==1:
     assert torch.equal(z,b['baseline_logits'])
     params=list(MODEL.parameters());gce=torch.autograd.grad(ce,params,retain_graph=True);gr=torch.autograd.grad(rank,params,retain_graph=True)
     a=torch.cat([g.flatten().double() for g in gce]);bgrad=torch.cat([g.flatten().double() for g in gr]);cos=float(torch.dot(a,bgrad)/(a.norm()*bgrad.norm())) if float(a.norm()*bgrad.norm()) else None
     gradrows.append(dict(arm=ARM,step=STEP,half_CE_grad_norm=float(a.norm()),half_rank_grad_norm=float(bgrad.norm()),cosine=cos,weighted_rank_vs_CE_norm_ratio=float(.1*bgrad.norm()/a.norm())))
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in MODEL.parameters());opt.step()
    writer.writerow(dict(arm=ARM,step=STEP,loss=float(loss.detach()),half_CE=float(ce.detach()),half_rank=float(rank.detach()),eligible_classes=len(counts),pairs=sum(counts),seconds=time.monotonic()-START));f.flush()
    coverage.append(dict(arm=ARM,step=STEP,**{f'class{c}_n':int((y==c).sum()) for c in range(4)},eligible_classes=len(counts),pairs=sum(counts)))
    if STEP in [1,50,100,150,200]:print(json.dumps(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START)),flush=True)
   opt.zero_grad(set_to_none=True);zf,mh=evaluate(MODEL,data,hold,ARM+'_step0200',single_label_metrics.evaluate,weights);fitz,mt=evaluate(MODEL,data,fit,ARM+'_fit_step0200',single_label_metrics.evaluate,weights)
   MODEL.cpu();final=state(MODEL);states[ARM]=final
   if ARM=='CE':
    equal={n:torch.equal(v,expected[n]) for n,v in MODEL.state_dict().items()};equal_logits=np.array_equal(zf,expected_z)
    save('CE_reproduction.json',dict(parameter_equal=equal,logits_exact=equal_logits,logits_max_abs_difference=float(np.max(np.abs(zf-expected_z))),historical_full_max_correct=int((expected_z.argmax(1)==expected_y).sum())))
    assert all(equal.values()) and equal_logits,'CE does not exactly reproduce historical actual max endpoint; stop before ranking'
   cp=H/(ARM+'_checkpoint0200.pt');assert not cp.exists();torch.save(dict(state_dict=MODEL.state_dict(),arm=ARM,step=200,initial_sha256=initial,final_sha256=final),cp)
   save(ARM+'_completed.json',dict(state='completed',updates=200,parameters=6152,checkpoint=cp.name,sha256=sha(cp),initial_sha256=initial,final_sha256=final))
   results[ARM]=dict(internal=mh,fit=mt);del opt;MODEL=None;gc.collect();torch.cuda.empty_cache()
 csvwrite('first_step_gradients.csv',gradrows);csvwrite('training_pair_coverage.csv',coverage)
 assert all(sha(p)==v for p,v in READ.items())
 save('completed.json',dict(state='completed',seed=0,updates={'CE':200,'CE_RANK':200},results=results,initial_sha256=initial,final_state_sha256=states,input_sha256=READ,inputs_unchanged=True,CE_historical_reproduction_exact=True,parameters_each=6152,original_EI_loaded=False,no79=True,no_Test=True,weight_search=False,extensions=False,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),next='STOP; independently verify outputs; no next experiment',keep_server_on=True))
 print('COMPLETED_TWO_FIXED_OBJECTIVES',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  if MODEL is not None and not (H/'failure_state.pt').exists():torch.save(dict(state_dict=MODEL.cpu().state_dict(),arm=ARM,last_attempted_step=STEP),H/'failure_state.pt')
  save('failed.json',dict(state='failed',arm=ARM,last_attempted_step=STEP,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
