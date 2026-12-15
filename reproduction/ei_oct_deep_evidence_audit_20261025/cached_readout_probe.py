"""Original six-tensor readout on cached features only; no encoder/model creation.
GPU arithmetic is solely the existing fc/route formula, under original BF16.
Stop numerical replay if existing single/mean cannot be reproduced exactly.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
T=Path(__file__).resolve().parent;R=T.parents[1]
S=R/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
P=R/'reproduction/ei_oct_redundancy_complementarity_audit_20261025'
torch.set_grad_enabled(False);torch.set_num_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=json.loads((T/'head_export_receipt.json').read_text());assert sha(T/'readout_state.npz')==receipt['readout_SHA256']
old=json.loads((P/'server_result_SHA256.json').read_text());assert sha(P/'reproduced_validation.npz')==old['reproduced_validation.npz']
zm=json.loads((S/'server_result_SHA256.json').read_text())
assert all(sha(S/f'{s}_per_OCT_CLS.npz')==zm[f'{s}_per_OCT_CLS.npz'] for s in ('train','val'))
state=dict(np.load(T/'readout_state.npz',allow_pickle=False));ws={k:torch.from_numpy(a).cuda() for k,a in state.items()}
v=dict(np.load(S/'val_per_OCT_CLS.npz',allow_pickle=False));cfp=torch.from_numpy(np.load(P/'reproduced_validation.npz',allow_pickle=False)['cfp_cls']).cuda()
h=torch.from_numpy(v['features']).cuda();bags=[h[int(a):int(b)] for a,b in zip(v['offsets'][:-1],v['offsets'][1:])]
def forward(hc,ho):
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  c=F.linear(hc,ws['cfp_W'],ws['cfp_b']);o=F.linear(ho,ws['oct_W'],ws['oct_b'])
  route=F.linear(torch.cat([hc,ho],1),ws['route_W'],ws['route_b']);g=torch.softmax(route,1)
  final=(torch.stack([c,o],1)*g.unsqueeze(-1)).sum(1)
 return {k:x.float().cpu().numpy() for k,x in dict(cfp=c,oct=o,route_logits=route,route=g,final=final).items()},dict(cfp=str(c.dtype),oct=str(o.dtype),route=str(g.dtype),final=str(final.dtype))
allout={};diff={}
for mode in ('single','mean'):
 out={};dt=None
 for start in range(0,79,8):
  indices=range(start,min(start+8,79));ho=torch.stack([bags[i][0] if mode=='single' else bags[i].mean(0) for i in indices]);ans,dt=forward(cfp[start:start+8],ho)
  for k,a in ans.items():out.setdefault(k,[]).append(a)
 out={k:np.concatenate(a) for k,a in out.items()};target=v[mode+'_logits']
 diff[mode]=dict(max_abs=float(np.max(abs(out['final']-target))),exact=bool(np.array_equal(out['final'],target)),argmax_exact=bool(np.array_equal(out['final'].argmax(1),target.argmax(1))),dtype=dt)
 allout[mode]=out
print(json.dumps(diff),flush=True)
with (T/'native_readout_replay.json').open('x') as f:json.dump(dict(checks=diff,encoder_forward_calls=0,backward=0,updates=0,no_Test=True),f,indent=2)
if not all(d['exact'] for d in diff.values()):
 print('STOP_NATIVE_REPLAY_NOT_EXACT; no approximate per-view final predictions emitted',flush=True)
 raise SystemExit(2)
np.savez_compressed(T/'native_val_components.npz',ids=v['ids'],labels=v['labels'],**{mode+'_'+k:a for mode,ans in allout.items() for k,a in ans.items()})
# Each slot uses original record batch8, matching original cached extraction.
flat={k:[None]*134 for k in ['oct','cfp','route_logits','route','final']}
for start in range(0,79,8):
 end=min(start+8,79)
 for slot in range(max(len(bags[i]) for i in range(start,end))):
  ho=torch.stack([bags[i][slot] if slot<len(bags[i]) else bags[i][0] for i in range(start,end)])
  ans,dt=forward(cfp[start:end],ho)
  for j,i in enumerate(range(start,end)):
   if slot<len(bags[i]):
    offset=int(v['offsets'][i])+slot
    for k in flat:flat[k][offset]=ans[k][j]
assert all(all(a is not None for a in vals) for vals in flat.values())
np.savez_compressed(T/'native_val_per_view_components.npz',**{k:np.stack(vals) for k,vals in flat.items()})
# Native LOO replay against every existing92 outputs, without running any encoder.
oldloo=dict(np.load(P/'loo_outputs.npz',allow_pickle=False));expected={(int(i),int(j)):a for i,j,a in zip(oldloo['record_indices'],oldloo['removed_indices'],oldloo['logits'])};actual={}
for start in range(0,79,8):
 end=min(start+8,79)
 for slot in range(max(len(bags[i]) for i in range(start,end))):
  active=[i for i in range(start,end) if len(bags[i])>1 and slot<len(bags[i])]
  if not active:continue
  pools=[torch.cat([bags[i][:slot],bags[i][slot+1:]],0).mean(0) if i in active else bags[i].mean(0) for i in range(start,end)]
  ans,dt=forward(cfp[start:end],torch.stack(pools))
  for i in active:actual[(i,slot)]={k:a[i-start] for k,a in ans.items()}
assert set(actual)==set(expected)
assert all(np.array_equal(actual[k]['final'],expected[k]) for k in actual)
keys=sorted(actual)
np.savez_compressed(T/'native_LOO_components.npz',record_indices=np.array([i for i,j in keys]),removed_indices=np.array([j for i,j in keys]),**{k:np.stack([actual[key][k] for key in keys]) for k in ['oct','cfp','route_logits','route','final']})
# Original OCT classifier only, all952 cached training instances; no labels used.
train=dict(np.load(S/'train_per_OCT_CLS.npz',allow_pickle=False));tf=torch.from_numpy(train['features']).cuda();logits=[]
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for start in range(0,len(tf),8):logits.append(F.linear(tf[start:start+8],ws['oct_W'],ws['oct_b']).float().cpu().numpy())
np.savez_compressed(T/'native_train_per_view_OCT.npz',logits=np.concatenate(logits))
assert all(np.array_equal(a,ws[k].cpu().numpy()) for k,a in state.items())
assert sha(T/'readout_state.npz')==receipt['readout_SHA256']
completion=dict(state='completed',time_unix=time.time(),single_mean_exact=True,all92_LOO_exact=True,per_view_val=134,per_view_train=952,encoder_forward_calls=0,head_and_route_arithmetic_only=True,parameters_unchanged=True,backward=0,updates=0,no_Test=True,peak_reserved_bytes=torch.cuda.max_memory_reserved())
with (T/'native_readout_completed.json').open('x') as f:json.dump(completion,f,indent=2)
with (T/'readout_result_SHA256.json').open('x') as f:json.dump({p.name:sha(p) for p in T.iterdir() if p.is_file() and p.suffix in ['.npz','.json','.py']},f,indent=2)
print(json.dumps(completion),flush=True)
