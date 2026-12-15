"""Frozen classifier arithmetic on already cached CLS only. No model or images."""
from pathlib import Path
import json,hashlib,time
import numpy as np
import torch
import torch.nn.functional as F
H=Path(__file__).resolve().parent; start=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
expected=json.loads((H/'preparation_receipt.json').read_text())['input_pack_sha256']
assert sha(H/'input_pack.npz')==expected
with np.load(H/'input_pack.npz',allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
torch.set_grad_enabled(False);torch.set_num_threads(2)
w={k[7:]:torch.from_numpy(v).cuda() for k,v in a.items() if k.startswith('weight_')}
h=torch.from_numpy(a['features']).cuda();hc=torch.from_numpy(a['cfp_cls']).cuda()
bags=[h[int(i):int(j)] for i,j in zip(a['offsets'][:-1],a['offsets'][1:])]
checks={};mean_scores=[];feature_scores=[];feature_pools=[]
with torch.inference_mode():
 for mode in ['single','mean']:
  outs={}
  for st in range(0,79,8):
   ed=min(st+8,79);ho=torch.stack([bags[i][0] if mode=='single' else bags[i].mean(0) for i in range(st,ed)])
   with torch.autocast('cuda',dtype=torch.bfloat16):
    c=F.linear(hc[st:ed],w['cfp_W'],w['cfp_b']);o=F.linear(ho,w['oct_W'],w['oct_b'])
    rg=F.linear(torch.cat([hc[st:ed],ho],1),w['route_W'],w['route_b']);g=torch.softmax(rg,1)
    z=(torch.stack([c,o],1)*g.unsqueeze(-1)).sum(1)
   for k,v in dict(cfp=c,oct=o,route_logits=rg,route=g,final=z).items():outs.setdefault(k,[]).append(v.float().cpu().numpy())
  outs={k:np.concatenate(v) for k,v in outs.items()}
  checks[mode]={k:bool(np.array_equal(v,a[mode+'_'+k])) for k,v in outs.items()}
  assert all(checks[mode].values()),('STOP_NATIVE_REPLAY',mode,checks)
 for st in range(0,79,8):
  ed=min(st+8,79);pool=[]
  for i in range(st,ed):
   bag=bags[i];k=len(bag);ordered=torch.sort(bag,dim=0).values
   med=ordered[k//2] if k%2 else (ordered[k//2-1]+ordered[k//2])/2
   pool.append(med)
  pooled=torch.stack(pool)
  with torch.autocast('cuda',dtype=torch.bfloat16):o=F.linear(pooled,w['oct_W'],w['oct_b'])
  feature_scores.append(o.float().cpu().numpy());feature_pools.append(pooled.cpu().numpy())
scores=np.concatenate(feature_scores);pools=np.concatenate(feature_pools);native_scores=scores.copy()
scores[a['counts']<=2]=a['mean_oct'][a['counts']<=2]
assert np.isfinite(scores).all() and all(np.array_equal(a['weight_'+k],v.cpu().numpy()) for k,v in w.items())
assert sha(H/'input_pack.npz')==expected
with (H/'feature_median_scores.npz').open('xb') as f:np.savez_compressed(f,ids=a['ids'],labels=a['labels'],OCT_scores=scores,native_before_identity_preservation=native_scores,pooled_CLS=pools)
receipt=dict(state='completed',native_single_and_mean_checks=checks,seconds=time.monotonic()-start,
 torch=torch.__version__,GPU=torch.cuda.get_device_name(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
 head_only_arithmetic=True,encoder_calls=0,model_instances=0,optimizer_instances=0,backward=0,updates=0,
 parameters_unchanged=True,input_pack_sha256=expected,result_sha256=sha(H/'feature_median_scores.npz'),
 low_K_identity_preservation_count=int((a['counts']<=2).sum()),no_Test=True)
with (H/'head_arithmetic_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
