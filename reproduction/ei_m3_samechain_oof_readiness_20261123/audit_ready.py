"""Reconcile two historical train-excluded lineages; do not read original Test or mixed119."""
from pathlib import Path
import json,hashlib,csv
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
A=R/'ei_upstream_excluded_single_chain_20261116_posix_verified/verified_download'
B=R/'ei_correction_calibration_protocol_20261118';D=B/'verified_download'
labels=('no_amd','dry_amd','pcv','wet_amd')
inputs={}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
 inputs[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p,h):
 inputs[str(p)]=sha(p);assert inputs[str(p)]==h
 with np.load(p,allow_pickle=False) as f:return dict(f)
def anno(p,ids):
 inputs[str(p)]=sha(p)
 s=[r.rsplit('\t',1) for r in p.read_text(encoding='utf-8-sig').splitlines() if r.strip()]
 assert [i for i,y in s]==ids and len(set(ids))==len(s) and all(y in labels for i,y in s)
 return [y for i,y in s]
def out_csv(n,data):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def out_json(n,data):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False)
a=load(A/'split_locked.json');b=load(B/'split_execution.json')
aa=set(a['fit_ids']);hh=set(a['holdout_ids']);f,c,v,q=(b[k] for k in ('upstream_ids','calibration_ids','development_ids','quarantine_ids'))
assert [len(z) for z in (f,c,v,q)]==[390,97,122,1]
assert len(set(f+c+v+q))==610 and set(f+c+q)==aa and set(v)==hh
def paths(ids):return {p for i in ids for p in i.replace(',',' ').split()}
assert len(paths(f+c+v))==sum(len(paths(s)) for s in (f,c,v))
ca=load(D/'calibration_export_completed.json');ha=load(A/'export_completed.json')
x=arr(A/'heldout122_outputs.npz',ha['output_SHA256']);z=arr(D/'calibration97_outputs.npz',ca['outputs_SHA256']['calibration97_outputs.npz'])
assert x['ids'].tolist()==a['holdout_ids'] and z['ids'].tolist()==c
assert ha['old_M3_loaded']==False and ha['no_M3_fit'] and ha['frozen_state_unchanged']
for k in ['CFP_logits','OCT_corrected_logits','route','CFP_CLS','OCT_mean_CLS']:
 assert np.isfinite(x[k]).all()
assert np.array_equal(np.stack((x['CFP_logits'],x['OCT_corrected_logits']),axis=1).__mul__(x['route'][:,:,None]).sum(1),x['new_EI_MSRA_median'])
counts=[]
for role,ls in [('upstream390',anno(B/'collections/upstream_unique/anno.txt',f)),('calibration97',anno(B/'collections/calibration97/anno.txt',c)),
  ('development122',anno(B/'collections/development122/anno.txt',v))]:
 ct=Counter(ls);counts.append(dict(role=role,N=len(ls),**{k:ct[k] for k in labels}))
for k,rr in enumerate((counts[1],counts[2])):
 if k==0:assert np.bincount(z['labels'],minlength=4).tolist()==[rr[l] for l in labels]
 if k==1:assert np.bincount(x['labels'],minlength=4).tolist()==[rr[l] for l in labels]
outs=[]
for root,source,stages in [(A,'new488_with_MSRA',['CFP','OCT','EI','MSRA']),(D,'new390_without_MSRA',['CFP','OCT','EI'])]:
 for stage in stages:
  q0=load(root/f'stages/{stage}/completed.json')
  assert q0['unique_seen']==(488 if root==A else 390) and not q0['Test']
  if root==D:assert not q0['calibration_seen'] and not q0['development_seen']
  else:assert q0['excluded122_seen_by_training'] is False and q0['validation_seen'] is False
  p=root/f'checkpoints/{stage}/runs_0/best_model.pkl';inputs[str(p)]=sha(p);assert inputs[str(p)]==q0['checkpoint_SHA256']
  outs.append(dict(source=source,stage=stage,N=q0['unique_seen'],sha256=q0['checkpoint_SHA256'],actual_seconds=q0['seconds']))
assert ha['records']==122 and ca['N']==97
out_csv('role_counts.csv',counts);out_csv('verified_checkpoints.csv',outs)
out_json('source_readiness.json',dict(status='PAIRS_NOT_AVAILABLE_EXACT_LEGACY_SOURCE', historical_candidate_cannot_reuse=True,
    clean_122_M110_exists=True,clean_97_with_MSRA_exists=False, current_488_used_all_calibration97=True,
    reusable_390_chain=['CFP','OCT','EI'], calibration_MSRA_pinned=False,
    train_excluded_97_and_122_same_chain_for_all_new_modules=False,
    model_forwards=0,parameters_updated=0,opened_original_test=False,opened_pooled119=False,patient_isolation='UNKNOWN',
    past_MSRA_only_seconds=next(o['actual_seconds'] for o in outs if o['stage']=='MSRA'),inputs=inputs))
print(counts)