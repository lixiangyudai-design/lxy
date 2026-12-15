"""CPU-only frozen affine arithmetic; no model instantiation or training."""
from pathlib import Path
import json,hashlib,csv,time,os,traceback
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parent;T=time.monotonic();READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def track(p,want=None):
 v=sha(p)
 if want is not None:assert v==want,str(p)
 READS[str(p)]=v;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8'))
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(n,rows):
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sigmoid(x):return np.exp(-np.logaddexp(0,-x))
DESCS=['mean','std','peak_excess','soft_support','effective_support']
def stats(a):
 peak=a.max(0);rel=a-peak;p=np.exp(rel);p/=p.sum(0)
 entropy=-(p*np.log(np.maximum(p,np.finfo(float).tiny))).sum(0)
 return np.stack([a.mean(0),a.std(0),peak-a.mean(0),sigmoid(a).mean(0),np.exp(entropy)/len(a)],axis=1)
def main():
 os.environ['CUDA_VISIBLE_DEVICES']='';torch.set_num_threads(4);torch.set_grad_enabled(False)
 save('started.json',dict(pid=os.getpid(),unix=time.time(),device='cpu',scope='Existing cached feature linear algebra'))
 protocol=read(H/'protocol.json');old=R/'ei_patch_dual_stream_ablation_20261109';mf=read(old/'source_manifest.json');lock=read(old/'split_locked.json')
 past=read(old/'completed.json');assert past['original115_logits_exact'] and past['parameters_unchanged']
 cp=R/'ei_dsmil_factor_controls_20261109/UNIFORM_checkpoint0200.pt';track(cp,past['inputs'][str(cp)])
 bundle=torch.load(cp,map_location='cpu',weights_only=True);assert bundle['mode']=='UNIFORM' and bundle['step']==200
 state=bundle['state_dict'];state_arrays={n:t.detach().numpy().copy() for n,t in state.items()}
 state_hash_before=hashlib.sha256(b''.join(n.encode()+state_arrays[n].tobytes() for n in sorted(state_arrays))).hexdigest();assert state_hash_before==bundle['final_sha256']
 cache=R/'ei_dsmil_patch_interface_20261108';arrays={}
 for n in ['train_metadata.npz','train_CFP_patches.npy','train_OCT_patches.npy']:track(cache/n,mf['raw_cache_hashes'][n])
 with np.load(cache/'train_metadata.npz',allow_pickle=False) as z:meta={k:z[k].copy() for k in z.files}
 cf=np.load(cache/'train_CFP_patches.npy',mmap_mode='r');oc=np.load(cache/'train_OCT_patches.npy',mmap_mode='r')
 hold=np.array(lock['holdout_indices']);assert len(hold)==122 and meta['ids'][hold].tolist()==lock['holdout_ids']
 pred={};ys=meta['labels'][hold];ids=meta['ids'][hold]
 for name in ['BASE','MEAN_ONLY_HALF','MAX_ONLY_HALF','DUAL_HALF']:
  p=old/(name+'.npz');track(p)
  with np.load(p,allow_pickle=False) as z:
   assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],ys);arrays[name]=z['logits'].copy();pred[name]=z['logits'].argmax(1)
 incfile=old/'branch_increments.npz';track(incfile)
 with np.load(incfile,allow_pickle=False) as z:
  assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],ys)
  ref_mean=z['delta_mean'].copy();ref_max=z['delta_max'].copy()
 assert np.array_equal(meta['baseline_logits'][hold],arrays['BASE'])
 assert int((pred['DUAL_HALF']==ys).sum())==115
 image_rows=[];record_rows=[];case_rows=[];record_stats=[];raw_scores={};offsets=[0];replay_mean=[];replay_max=[];all_scores=[]
 names=['no_amd','dry_amd','pcv','wet_amd']
 for pos,idx in enumerate(hold):
  y=int(ys[pos]);bm=pred['MEAN_ONLY_HALF'][pos]==y;bx=pred['MAX_ONLY_HALF'][pos]==y;baseok=pred['BASE'][pos]==y;dualok=pred['DUAL_HALF'][pos]==y
  group='both_single_correct' if bm and bx else 'mean_single_only_correct' if bm else 'max_single_only_correct' if bx else 'both_single_wrong'
  subgroup='shared_baseline_error_correction' if not baseok and bm and bx else 'mean_unique_correction' if not baseok and bm else 'max_unique_correction' if not baseok and bx else 'dual_only_correction' if not baseok and dualok else 'baseline_error_still_wrong' if not baseok else 'dual_new_error' if not dualok else 'unchanged_baseline_correct'
  context=dict(record_index=int(idx),id=str(ids[pos]),label=y,class_name=names[y],group=group,subgroup=subgroup,baseline_prediction=int(pred['BASE'][pos]),mean_prediction=int(pred['MEAN_ONLY_HALF'][pos]),max_prediction=int(pred['MAX_ONLY_HALF'][pos]),dual_prediction=int(pred['DUAL_HALF'][pos]),oct_count=int(meta['counts'][idx]))
  case_rows.append(context);rs=np.zeros((2,2,2,4,5));means=[];maxes=[]
  for mod,features in enumerate([[cf[idx]],[oc[k] for k in range(meta['offsets'][idx],meta['offsets'][idx+1])]]):
   pfx=f'branches.{mod}.';wm=state_arrays[pfx+'bag.fcc.weight'].astype(float).sum(1);bmean=state_arrays[pfx+'bag.fcc.bias'].astype(float)
   wx=state_arrays[pfx+'instance.fc.0.weight'].astype(float);bmax=state_arrays[pfx+'instance.fc.0.bias'].astype(float)
   pieces=[];mm=[];xx=[]
   for image,Hpatch in enumerate(features):
    assert Hpatch.shape==(1024,768) and np.isfinite(Hpatch).all()
    scores=np.stack([np.asarray(Hpatch,dtype=float)@wm.T+bmean,np.asarray(Hpatch,dtype=float)@wx.T+bmax])
    assert np.isfinite(scores).all();all_scores.append(scores.astype(np.float32));offsets.append(offsets[-1]+1)
    # Strongest other class per Patch; score descriptor excludes labels.
    margin=np.stack([scores[:,:,c]-np.max(np.delete(scores,c,axis=2),axis=2) for c in range(4)],axis=2)
    st=np.stack([[stats(scores[h]),stats(margin[h])] for h in range(2)])
    pieces.append(st);mm.append(scores[0].mean(0));xx.append(scores[1].max(0))
    for head in range(2):
     for space in range(2):
      for c in range(4):
       row=dict(**context,modality=['CFP','OCT'][mod],image_index=image,head=['mean_head','max_head'][head],score_space=['raw','class_vs_other_margin'][space],evidence_class=c)
       row.update({k:float(st[head,space,c,j]) for j,k in enumerate(DESCS)});image_rows.append(row)
   rs[mod]=np.mean(pieces,axis=0);means.append(np.mean(mm,0));maxes.append(np.mean(xx,0))
  route=meta['route'][idx].astype(float);assert np.isfinite(route).all() and abs(route.sum()-1)<1e-5
  replay_mean.append(route@np.stack(means));replay_max.append(route@np.stack(maxes))
  record_stats.append(rs)
  for mod in range(2):
   for head in range(2):
    for space in range(2):
     for c in range(4):
      row=dict(**context,modality=['CFP','OCT'][mod],head=['mean_head','max_head'][head],score_space=['raw','class_vs_other_margin'][space],evidence_class=c,route_weight=float(route[mod]))
      row.update({k:float(rs[mod,head,space,c,j]) for j,k in enumerate(DESCS)});record_rows.append(row)
 a=np.array(replay_mean);b=np.array(replay_max)
 errors=dict(mean=float(np.abs(a-ref_mean).max()),max=float(np.abs(b-ref_max).max()))
 assert np.allclose(a,ref_mean,atol=1e-5,rtol=1e-5) and np.allclose(b,ref_max,atol=1e-5,rtol=1e-5),errors
 csvout('per_record_response_statistics.csv',record_rows);csvout('per_image_response_statistics.csv',image_rows);csvout('record_groups.csv',case_rows)
 # Save actual reconstructed raw perPatch scores for independent CPU checking, no new backbone outputs.
 with (H/'frozen_patch_class_scores.npz').open('xb') as f:np.savez_compressed(f,scores=np.stack(all_scores),ids=ids,labels=ys,record_stats=np.stack(record_stats))
 csvout('input_SHA256.csv',[dict(path=p,sha256=v) for p,v in READS.items()])
 assert all(sha(p)==v for p,v in READS.items())
 assert all(np.array_equal(state_arrays[n],t.numpy()) for n,t in state.items())
 save('completed.json',dict(state='completed',device='cpu',records=122,images=len(all_scores),classes=names,record_statistic_shape=list(np.stack(record_stats).shape),head_replay_max_abs_error=errors,replay_atol=1e-5,replay_rtol=1e-5,predictions_source='Prior exact GPU artifacts; not replaced by CPU replay',checkpoint_state_unchanged=True,input_hashes_unchanged=True,updates=0,backward=0,optimizer_instances=0,original_EI_forward=0,Test_access=False,validation79_access=False,feature_extraction=False,elapsed_seconds=time.monotonic()-T,group_counts={k:sum(r['group']==k for r in case_rows) for k in sorted(set(r['group'] for r in case_rows))},subgroup_counts={k:sum(r['subgroup']==k for r in case_rows) for k in sorted(set(r['subgroup'] for r in case_rows))}))
 print(json.dumps(json.loads((H/'completed.json').read_text()),ensure_ascii=False))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(error=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
