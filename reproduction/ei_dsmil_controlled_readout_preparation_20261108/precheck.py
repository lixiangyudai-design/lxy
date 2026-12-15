"""CPU real training batch, initial equality and gradients; zero parameter updates."""
from pathlib import Path
import json,csv,hashlib,time,sys,traceback
import numpy as np
import torch
from readouts import DiagnosticReadout,dual_loss
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;START=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def main():
 cfg=json.loads((H/'fixed_protocol.json').read_text(encoding='utf-8'))
 assert cfg['training_execution']=='NOT_AUTHORIZED_IN_THIS_STAGE'
 source=H.parent/'ei_dsmil_patch_interface_20261108';split=json.loads((H/'split_locked.json').read_text(encoding='utf-8'))
 manifest=json.loads((H/'source_manifest.json').read_text(encoding='utf-8'));protected={}
 for n,w in manifest['copies'].items():assert sha(H/n)==w,n;protected[str(H/n)]=w
 for n in ['train_CFP_patches.npy','train_OCT_patches.npy','train_metadata.npz']:
  w=manifest['raw_cache_hashes'][n];assert sha(source/n)==w,n;protected[str(source/n)]=w
 cp=ROOT/'reproduction/lmf_integration_zero_train_20261104/paired_train_CLS.npz'
 assert sha(cp)==manifest['paired_train_SHA256'];protected[str(cp)]=manifest['paired_train_SHA256']
 with np.load(source/'train_metadata.npz',allow_pickle=False) as z:meta={k:z[k].copy() for k in z.files}
 with np.load(ROOT/'reproduction/lmf_integration_zero_train_20261104/paired_train_CLS.npz',allow_pickle=False) as z:cls={k:z[k].copy() for k in z.files}
 assert np.array_equal(meta['ids'],cls['ids']) and np.array_equal(meta['labels'],cls['labels']) and np.array_equal(meta['counts'],cls['candidate_counts'])
 fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 assert meta['ids'][fit].tolist()==split['fit_ids'] and meta['ids'][hold].tolist()==split['holdout_ids']
 idx=fit[:8];cfp=np.load(source/'train_CFP_patches.npy',mmap_mode='r');octs=np.load(source/'train_OCT_patches.npy',mmap_mode='r')
 batch=dict(CFP_patch=[torch.from_numpy(np.array(cfp[i],copy=True)) for i in idx],OCT_patches=[[torch.from_numpy(np.array(octs[k],copy=True)) for k in range(meta['offsets'][i],meta['offsets'][i+1])] for i in idx],CFP_CLS=torch.from_numpy(cls['cfp'][idx].copy()),OCT_mean_CLS=torch.from_numpy(cls['oct_mean'][idx].copy()),route=torch.from_numpy(meta['route'][idx].copy()),baseline_logits=torch.from_numpy(meta['baseline_logits'][idx].copy()))
 labels=torch.from_numpy(meta['labels'][idx].copy()).long()
 weights=1/torch.tensor(split['fit_class_counts'],dtype=torch.float32)
 torch.set_num_threads(4)
 models={}
 for mode in ['CLS','FULL','MEAN_QUERY']:
  with torch.random.fork_rng(devices=[]):torch.manual_seed(0);models[mode]=DiagnosticReadout(mode).cpu()
 models['MEAN_QUERY'].load_state_dict(models['FULL'].state_dict(),strict=True)
 rows=[];checks={}
 for mode,m in models.items():
  before=state(m);out=m(batch)
  assert all(torch.equal(out[k],batch['baseline_logits']) for k in ['bag','aux','evaluation']),mode
  assert torch.count_nonzero(out['bag_increment'])==0 and torch.count_nonzero(out['aux_increment'])==0
  loss=dual_loss(out,labels,weights);assert torch.isfinite(loss)
  loss.backward()
  for n,v in m.named_parameters():
   assert v.grad is not None and torch.isfinite(v.grad).all(),(mode,n)
   norm=float(v.grad.norm())
   terminal=('.instance.fc.0.' in n or '.bag.fcc.' in n) if mode!='CLS' else ('.bag.' in n or '.aux.' in n)
   assert (norm>0) if terminal else (norm==0),(mode,n,norm)
   rows.append(dict(arm=mode,parameter=n,parameters=v.numel(),gradient_present=True,finite=True,norm=norm,initial_expectation='nonzero output head' if terminal else 'zero at step0 because output heads are zero initialized'))
  assert before==state(m)
  for v in m.parameters():v.grad=None
  assert all(v.grad is None for v in m.parameters())
  checks[mode]=dict(parameters=sum(v.numel() for v in m.parameters()),initial_baseline_max_difference=0.0,initial_both_streams_exact=True,loss=float(loss.detach()),state_before=before,state_after=state(m),gradients_cleared=True,updates=0)
 assert checks['FULL']['parameters']==checks['MEAN_QUERY']['parameters']==260624
 assert checks['CLS']['parameters']==261088
 for key in ['CFP_CLS','OCT_mean_CLS','route','baseline_logits']:assert batch[key].grad is None and not batch[key].requires_grad
 for x in batch['CFP_patch']+[x for bag in batch['OCT_patches'] for x in bag]:assert x.grad is None and not x.requires_grad
 assert all(sha(p)==w for p,w in protected.items())
 with (H/'initial_gradient_paths.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save('precheck_passed.json',dict(status='INITIAL_EQUIVALENCE_AND_OUTPUT_GRADIENT_PASS_NO_UPDATES',device='cpu',records=idx.tolist(),record_ids=meta['ids'][idx].tolist(),training_label_counts_in_batch=np.bincount(meta['labels'][idx],minlength=4).tolist(),OCT_counts=meta['counts'][idx].tolist(),arms=checks,source_hashes_before_after=protected,original_EI_loaded=False,original_EI_forward_calls=0,optimizer_instances=0,updates=0,classification_metrics=0,Test_access=False,queries_step0_zero_expected=True,queries_after_first_update='NOT_RUN; must check during a separately authorized run without extra update budget',elapsed_seconds=time.monotonic()-START,next='STOP; protocol ready, training not run'))
 print(json.dumps(dict(status='PRECHECK_PASS_NO_UPDATES',arms=checks,elapsed_seconds=time.monotonic()-START)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('precheck_failed.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),updates=0,next='STOP_NO_RETRY'));raise
