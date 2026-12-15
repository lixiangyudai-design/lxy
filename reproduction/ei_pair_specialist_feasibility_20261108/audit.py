"""Cached-output pair-specialist coverage and probability-interface audit only."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,urllib.request
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent.parent;READS={};CN=['no_amd','dry_amd','pcv','wet_amd']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(z):
 e=np.exp(z.astype(np.float64)-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

def main():
 train=arr(R/'reproduction/ei_local_response_probe_20261106/train_baseline_reference.npz');val=arr(R/'reproduction/ei_local_response_probe_20261106/val_baseline_reference.npz')
 assert READS[str(R/'reproduction/ei_local_response_probe_20261106/train_baseline_reference.npz')]=='17eaed7e66efe2ffcdbd564328ea3617219a02be4613fcd83f37b7723f9b0637'
 assert READS[str(R/'reproduction/ei_local_response_probe_20261106/val_baseline_reference.npz')]=='1e21c0b500544c4f7268d9c7a6be715bc72e0718bdd2462e3ba34e36f3aba742'
 split=read(R/'reproduction/ei_local_response_probe_20261106/split_locked.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices']);assert train['ids'][fit].tolist()==split['fit_ids'] and train['ids'][hold].tolist()==split['holdout_ids']
 assert not set(train['ids'])&set(val['ids'])
 summaries=[];cases=[];interfaces=[];outcome_types=[]
 for name,d,ix in [('train610',train,np.arange(610)),('fit488',train,fit),('internal122',train,hold),('development79',val,np.arange(79))]:
  z=d['baseline_logits'][ix];y=d['labels'][ix];pred=z.argmax(1);p=prob(z);eligible=np.isin(pred,[2,3]);truepair=np.isin(y,[2,3]);correct=pred==y
  cross=eligible&truepair&~correct;blocked=(~eligible)&(~correct);outside_true=eligible&~truepair
  s=p[:,2]+p[:,3];q=p[:,2]/s
  reconstructed=p.copy();reconstructed[:,2]=s*q;reconstructed[:,3]=s*(1-q)
  assert np.array_equal(reconstructed.argmax(1),pred)
  # Interface negative control, not a proposed classifier: a zero logit givesq=.5.
  naive=p.copy();naive[eligible,2]=s[eligible]/2;naive[eligible,3]=s[eligible]/2
  naivepred=naive.argmax(1)
  # Difference-form factorization is algebra only; no learned specialist exists.
  difference=p.copy();shift=s*(q-q);difference[eligible,2]+=shift[eligible];difference[eligible,3]-=shift[eligible]
  assert np.array_equal(difference,p)
  summaries.append(dict(split=name,N=len(ix),baseline_correct=int(correct.sum()),baseline_errors=int((~correct).sum()),eligible_predicted_PCV_wet=int(eligible.sum()),protected_correct_inside_pair=int((eligible&correct).sum()),protected_correct_outside_pair=int((~eligible&correct).sum()),potentially_correctable_cross_pair_errors=int(cross.sum()),eligible_true_outside_pair_errors=int(outside_true.sum()),unreachable_errors_outside_routing=int(blocked.sum()),ideal_label_oracle_upper_correct=int(correct.sum()+cross.sum()),true_PCV_training_or_evaluation_records=int((y==2).sum()),true_wet_training_or_evaluation_records=int((y==3).sum())))
  interfaces.append(dict(split=name,conditional_factorization_max_probability_error=float(np.abs(reconstructed-p).max()),conditional_factorization_prediction_changes=int((reconstructed.argmax(1)!=pred).sum()),zero_binary_head_q_half_prediction_changes=int((naivepred!=pred).sum()),zero_binary_head_q_half_pair_to_outside_changes=int((eligible&~np.isin(naivepred,[2,3])).sum()),difference_form_initial_probability_bitwise_equal=True,outside_pair_identity_rule_uses_labels=False))
  for j,i in enumerate(ix):
   tag='PROTECT_PAIR_CORRECT' if eligible[j] and correct[j] else 'POTENTIAL_PAIR_CORRECTION_LABEL_ORACLE_ONLY' if cross[j] else 'ROUTED_BUT_TRUE_CLASS_OUTSIDE_PAIR_NOT_CORRECTABLE' if outside_true[j] else 'PROTECT_OUTSIDE_CORRECT' if correct[j] else 'OUTSIDE_ROUTING_NOT_CORRECTABLE'
   r=dict(split=name,record_id=str(d['ids'][i]),true_class=CN[int(y[j])],baseline_prediction=CN[int(pred[j])],OCT_count=int(d['counts'][i]),eligible_by_prediction=bool(eligible[j]),case_type=tag,pair_probability_mass=float(s[j]),baseline_conditional_PCV_probability=float(q[j]),outside_max_probability=float(p[j,:2].max()))
   for k,c in enumerate(CN):r['prob_'+c]=float(p[j,k])
   cases.append(r)
  for (a,b),n in Counter((CN[int(a)],CN[int(b)]) for a,b in zip(y[~correct],pred[~correct])).items():outcome_types.append(dict(split=name,true_class=a,predicted_class=b,N=n))
 table('coverage_summary.csv',summaries);table('coverage_and_protection_cases.csv',cases);table('existing_confusions.csv',outcome_types);table('probability_interface_checks.csv',interfaces)
 features=[]
 for s,d in [('train',train),('val',val)]:
  path=R/f'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_{s}_CLS.npz';a=arr(path)
  assert all(np.array_equal(a[k],d[k]) for k in ['ids','labels'])
  features.append(dict(split=s,path=str(path),sha256=sha(path),CFP_shape=list(a['cfp'].shape),OCT_shape=list(a['oct_mean'].shape),proposed_concat_dimension=1536,identity_alignment=True,source='Frozen current same-state CLS,upstream task-fitted,notOOF'))
  rawpath=R/f'reproduction/ei_raw_patch_region_probe_20261108/verified_download/{s}_raw_regions.npz';raw=arr(rawpath);assert all(np.array_equal(raw[k],d[k]) for k in ['ids','labels','baseline_logits'])
  features.append(dict(split=s,path=str(rawpath),sha256=sha(rawpath),raw_region_shape=list(raw['raw_regions'].shape),identity_alignment=True,source='Raw768 four-region summaries;not whole1024patch tensors'))
 save('feature_inventory.json',features)
 # Pin actual author sources, never run their training/download entrypoints.
 source_dir=H/'author_sources';source_dir.mkdir();author=[]
 try:
  req=urllib.request.Request('https://api.github.com/repos/howardchina/DivGI/commits/main',headers={'User-Agent':'EI-readonly-audit'})
  commit=json.loads(urllib.request.urlopen(req,timeout=20).read())['sha']
  for n in ['models/get_model.py','train_update_ab.py','README.md']:
   url=f'https://raw.githubusercontent.com/howardchina/DivGI/{commit}/{n}';body=urllib.request.urlopen(url,timeout=20).read();dest=source_dir/n.replace('/','__')
   with dest.open('xb') as f:f.write(body)
   author.append(dict(original_path=n,commit=commit,url=url,local=str(dest),sha256=sha(dest),executed=False))
 except Exception as e:author.append(dict(status='SOURCE_FETCH_INCOMPLETE',error=str(e)))
 save('author_source_manifest.json',author)
 for n in ['nets/ei_fusion.py','nets/base_net.py','reproduction/smsa_patch_adapter.py']:
  READS[str(R/n)]=sha(R/n)
 stamp=datetime.now(timezone(timedelta(hours=8))).isoformat();save('completion.json',dict(time=stamp,scope='Existing train/val caches,static source and probability algebra only',summaries=summaries,interfaces=interfaces,source_hashes=READS,
  interpretation='Label oracle upper bounds describe opportunity only,not reachable accuracy or deployed routing. No target labels used as routing inputs.',
  new_model_implemented=False,model_forwards=0,backward_calls=0,optimizer_instances=0,training_updates=0,Test_access=False,
  decision='GO_FOR_INITIALIZATION_AND_INTERFACE_DESIGN_ONLY;NOT_APPROVED_AS_EFFECTIVE_METHOD',next='STOP_NO_TRAINING'))
 print(json.dumps(dict(summaries=summaries,interfaces=interfaces,author_sources=author),ensure_ascii=False))

if __name__=='__main__':main()
