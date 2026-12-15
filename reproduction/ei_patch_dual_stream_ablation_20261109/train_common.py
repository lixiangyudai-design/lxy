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
