"""Exactly three locked cached-feature readouts, <=200 updates each; no EI training."""
from pathlib import Path
import os,sys,json,csv,time,hashlib,traceback,importlib.util,subprocess,gc
import numpy as np
import torch
from readouts import DiagnosticReadout,dual_loss
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;START=time.monotonic();ARM=None;STEP=0;MODEL=None;INPUTS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p):INPUTS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
class Cache:
 def __init__(self,split,manifest):
  old=H.parent/'ei_dsmil_patch_interface_20261108';self.split=split
  for n in [f'{split}_metadata.npz',f'{split}_CFP_patches.npy',f'{split}_OCT_patches.npy']:
   p=old/n;want=manifest['raw_cache_hashes'][n];assert sha(p)==want,n;INPUTS[str(p)]=want
  with np.load(old/f'{split}_metadata.npz',allow_pickle=False) as z:self.meta={k:z[k].copy() for k in z.files}
  cp=ROOT/f'reproduction/lmf_integration_zero_train_20261104/paired_{split}_CLS.npz'
  want=manifest['paired_'+split+'_SHA256'];assert sha(cp)==want;INPUTS[str(cp)]=want
  with np.load(cp,allow_pickle=False) as z:self.cls={k:z[k].copy() for k in z.files}
  assert np.array_equal(self.meta['ids'],self.cls['ids']) and np.array_equal(self.meta['labels'],self.cls['labels']) and np.array_equal(self.meta['counts'],self.cls['candidate_counts'])
  self.cf=np.load(old/f'{split}_CFP_patches.npy',mmap_mode='r');self.oc=np.load(old/f'{split}_OCT_patches.npy',mmap_mode='r')
 def batch(self,idx,mode,device):
  m=self.meta;idx=np.array(idx,dtype=int)
  def tensor(a):return torch.from_numpy(np.array(a,copy=True)).to(device)
  b=dict(CFP_CLS=tensor(self.cls['cfp'][idx]),OCT_mean_CLS=tensor(self.cls['oct_mean'][idx]),route=tensor(m['route'][idx]),baseline_logits=tensor(m['baseline_logits'][idx]))
  b['CFP_patch']=[None]*len(idx) if mode=='CLS' else [tensor(self.cf[i]) for i in idx]
  b['OCT_patches']=[None]*len(idx) if mode=='CLS' else [[tensor(self.oc[k]) for k in range(m['offsets'][i],m['offsets'][i+1])] for i in idx]
  return b,tensor(m['labels'][idx]).long()
def metrics(z,y):
 r=EVALUATE(z,y)['metrics']['softmax'];r['correct']=int((z.argmax(1)==y).sum());r['N']=len(y);return r
def evaluation(model,data,idx,weights,tag):
 model.eval();out=[];losses=[]
 with torch.inference_mode():
  for start in range(0,len(idx),8):
   b,y=data.batch(idx[start:start+8],model.mode,'cuda');r=model(b)
   if tag=='step0000':assert all(torch.equal(r[k],b['baseline_logits']) for k in ['bag','aux','evaluation'])
   out.append(r['evaluation'].cpu().numpy());losses.append(float(dual_loss(r,y,weights)))
 z=np.concatenate(out);ys=data.meta['labels'][idx];r=metrics(z,ys)
 # Report unweighted CE for the whole evaluation set, no misleading batch weighted averaging.
 r['validation_CE']=float(torch.nn.functional.cross_entropy(torch.from_numpy(z).double(),torch.from_numpy(ys).long()))
 with (H/f'{model.mode}_{tag}.npz').open('xb') as f:np.savez_compressed(f,ids=data.meta['ids'][idx],labels=ys,logits=z)
 save(f'{model.mode}_{tag}.json',r);return r
def main():
 global ARM,STEP,MODEL,EVALUATE
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Locked three-arm cached feature readout training only; no original EI loading'))
 assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied; stop without retry'
 cfg=read(H/'execution_protocol.json');locked=read(H/'fixed_protocol.json');manifest=read(H/'source_manifest.json');split=read(H/'split_locked.json');sched=read(H/'fixed_batch_schedule.json')
 assert cfg['run_authorized'] and locked['updates_per_arm']==200 and locked['batch_size']==8
 assert sha(H/'fixed_batch_schedule.json')==locked['batch_schedule_sha256']
 for n,w in read(H/'payload_SHA256.json').items():assert sha(H/n)==w,n;INPUTS[str(H/n)]=w
 for n,w in manifest['copies'].items():assert sha(H/n)==w,n
 spec=importlib.util.spec_from_file_location('locked_metrics',H/'single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);EVALUATE=mod.evaluate
 torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True)
 data=Cache('train',manifest);fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert data.meta['ids'][fit].tolist()==split['fit_ids'] and data.meta['ids'][hold].tolist()==split['holdout_ids']
 assert np.bincount(data.meta['labels'][fit],minlength=4).tolist()==split['fit_class_counts']
 assert len(sched['batches'])==200 and all(len(b)==8 and set(b)<=set(fit) for b in sched['batches'])
 base=metrics(data.meta['baseline_logits'][hold],data.meta['labels'][hold]);save('internal_baseline.json',base)
 models={}
 for mode in locked['arms']:
  with torch.random.fork_rng(devices=[]):torch.manual_seed(0);models[mode]=DiagnosticReadout(mode)
 models['MEAN_QUERY'].load_state_dict(models['FULL'].state_dict(),strict=True)
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32,device='cuda')
 results={};grad_rows=[]
 with (H/'training_loss.csv').open('x',encoding='utf-8',newline='') as log:
  writer=csv.DictWriter(log,fieldnames=['arm','step','loss','seconds']);writer.writeheader()
  for ARM in locked['arms']:
   STEP=0;MODEL=models[ARM].cuda();assert sum(p.numel() for p in MODEL.parameters())==locked['parameters'][ARM]
   initial=state(MODEL);evaluation(MODEL,data,hold,weights,'step0000');MODEL.train()
   opt=torch.optim.Adam(MODEL.parameters(),lr=0.001,weight_decay=0)
   for STEP,idx in enumerate(sched['batches'],1):
    b,y=data.batch(idx,ARM,'cuda');opt.zero_grad(set_to_none=True);out=MODEL(b)
    if STEP==1:assert all(torch.equal(out[k],b['baseline_logits']) for k in ['bag','aux','evaluation'])
    loss=dual_loss(out,y,weights);assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in MODEL.parameters())
    if STEP<=2:
     norms={}
     for n,p in MODEL.named_parameters():
      value=float(p.grad.double().norm());grad_rows.append(dict(arm=ARM,step=STEP,parameter=n,norm=value))
      if '.bag.q.' in n:norms[n.split('.')[1]]=norms.get(n.split('.')[1],0)+value
     if ARM!='CLS' and STEP==2:assert len(norms)==2 and all(v>0 for v in norms.values()),('query not learning after first update',norms)
    opt.step();writer.writerow(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START));log.flush()
    if STEP in [1,2,50,100,150,200]:print(json.dumps(dict(arm=ARM,step=STEP,loss=float(loss.detach()),seconds=time.monotonic()-START)),flush=True)
   opt.zero_grad(set_to_none=True);results[ARM]=evaluation(MODEL,data,hold,weights,'step0200')
   file=H/f'{ARM}_checkpoint0200.pt';assert not file.exists();torch.save(dict(state_dict=MODEL.cpu().state_dict(),mode=ARM,step=200,initial_sha256=initial,final_sha256=state(MODEL),protocol_sha256=sha(H/'execution_protocol.json')),file)
   save(f'{ARM}_completed.json',dict(state='completed',updates=200,checkpoint=file.name,sha256=sha(file),parameters_changed=initial!=state(MODEL)))
   del opt;MODEL=None;gc.collect();torch.cuda.empty_cache()
 with (H/'initial_two_step_gradients.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(grad_rows[0]));w.writeheader();w.writerows(grad_rows)
 full=results['FULL'];others=[base,results['CLS'],results['MEAN_QUERY']]
 gate=dict(correct_above_all=all(full['correct']>v['correct'] for v in others),F1_above_all=all(full['F1']>v['F1'] for v in others),mAP_protected=full['mAP']>=base['mAP'],mS2_protected=full['mS2']>=base['mS2'],all_recalls_protected=all(a>=b for a,b in zip(full['recall'],base['recall'])))
 save('internal_gate.json',dict(checks=gate,passed=all(gate.values()),no_reselection=True))
 if all(gate.values()):
  validation=Cache('val',manifest);model=models['FULL'].cuda();evaluation(model,validation,np.arange(79),weights,'val79_endpoint');model.cpu();torch.cuda.empty_cache()
 else:save('val79_NOT_RUN.json',dict(reason='Pre-fixed internal gate failed; no trained79evaluation',classification_metrics=False))
 assert all(sha(p)==v for p,v in INPUTS.items())
 save('completed.json',dict(state='completed',updates_per_arm={k:200 for k in results},results=results,internal_gate=gate,internal_passed=all(gate.values()),original_cached_sources_unchanged=True,original_EI_loaded=False,original_mean_module2_preserved_in_baseline=True,Test_access=False,search=False,extension=False,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),inputs=INPUTS,next='STOP_WAIT_USER; no next experiment',keep_server_on=True))
 print('COMPLETED_LOCKED_THREE_ARM_SCREEN',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  if MODEL is not None:
   file=H/'failure_state.pt'
   if not file.exists():torch.save(dict(state_dict=MODEL.cpu().state_dict(),arm=ARM,last_attempted_step=STEP),file)
  save('failed.json',dict(state='failed',arm=ARM,last_attempted_step=STEP,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START,next='STOP_NO_RETRY'));raise
