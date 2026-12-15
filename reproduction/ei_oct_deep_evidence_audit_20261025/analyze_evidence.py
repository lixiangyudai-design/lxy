"""All-record cached class evidence, affine identity, and exact readout decomposition.
No model training, inference rule fitting, weight search, or new backbone forward.
"""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import csv,hashlib,json
import numpy as np
T=Path(__file__).resolve().parent;R=T.parents[1]
Z=R/'reproduction/ei_oct_multi_instance_zero_train_20261025';S=Z/'layout_consistent_run'
P=R/'reproduction/ei_oct_redundancy_complementarity_audit_20261025';A=R/'reproduction/ei_oct_abmil_single_screen_20261025'
inputs={}
def mark(p):
 p=Path(p);inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def load(p):return dict(np.load(mark(p),allow_pickle=False))
def save(n,d):
 with (T/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def csvsave(n,rows):
 with (T/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def soft(z):
 z=np.asarray(z,dtype=np.float64);v=np.exp(z-z.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
classes=['no_amd','dry_amd','pcv','wet_amd']
for folder in [S,A,P]:
 manifest=read(folder/'server_result_SHA256.json')
 for n,h in manifest.items():assert hashlib.sha256(mark(folder/n).read_bytes()).hexdigest()==h,(folder,n)
newmanifest=read(T/'readout_result_SHA256.json')
# The exporter opened the manifest before listing JSON files and therefore
# recorded its own then-empty hash. Preserve it; validate all actual payloads.
assert newmanifest['readout_result_SHA256.json']==hashlib.sha256(b'').hexdigest()
for n,h in newmanifest.items():
 if n!='readout_result_SHA256.json':assert hashlib.sha256(mark(T/n).read_bytes()).hexdigest()==h,n
save('manifest_self_reference_audit.json',dict(issue='new exporter manifest included its own then-empty file',original_manifest_preserved=True,self_entry_excluded_only=True,all_other_payloads_verified=True,authoritative_historical_manifests_unaffected=True,attempt1='analysis stopped at checksum check before writing numerical outputs',training_failure=False))
receipt=read(T/'head_export_receipt.json');inventory=read(A/'frozen_state_before.json')
assert all(v==inventory[n] for n,v in receipt['tensors'].items())
assert read(T/'native_readout_completed.json')['all92_LOO_exact']
scope=read(T/'source_and_scope_review.json')
for rel,h in scope['input_SHA256'].items():assert hashlib.sha256(mark(R/rel).read_bytes()).hexdigest()==h
for rel in ['nets/base_net.py','nets/processor.py','reproduction/smsa_patch_adapter.py',
            'reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py']:
 mark(R/rel)
cache={s:load(S/f'{s}_per_OCT_CLS.npz') for s in ('train','val')}
author=read(Z/'authorized_records.json');im=read(Z/'candidate_image_manifest.json');read(Z/'duplicate_image_groups.json')
index={s:{str(rid):i for i,rid in enumerate(c['ids'])} for s,c in cache.items()}
align=[]
for split in ('train','val'):
 fn='mmc-amd_train_balance' if split=='train' else 'mmc-amd_val';lines=mark(R/f'datasplit/{fn}/anno.txt').read_text(encoding='utf-8-sig').splitlines();ids={}
 for line in lines:
  rid,label=line.split('\t');assert rid not in ids or ids[rid]==label;ids[rid]=label
 c=cache[split];records=[r for r in author if r['split']==split]
 assert list(ids)==c['ids'].tolist()==[r['record_id'] for r in records]
 assert [classes.index(y) for y in ids.values()]==c['labels'].tolist()
 assert c['offsets'][0]==0 and c['offsets'][-1]==len(c['features']) and np.array_equal(np.diff(c['offsets']),c['candidate_counts'])
 assert np.isfinite(c['features']).all() and c['features'].shape[1]==768
 for r,k in zip(records,c['candidate_counts']):assert len(r['OCT_paths'])==k==r['OCT_candidates']
 align.append(dict(split=split,annotation_rows=len(lines),unique=len(ids),features=len(c['features']),K_distribution=dict(Counter(map(int,c['candidate_counts']))),class_counts=dict(Counter(ids.values())),full_ID_label_offsets_aligned=True))
assert not set(index['train'])&set(index['val'])
v=cache['val'];ab=load(A/'validation_step0147.npz');cfp=load(P/'reproduced_validation.npz')['cfp_cls'];native=load(T/'native_val_components.npz');views=load(T/'native_val_per_view_components.npz');trainnative=load(T/'native_train_per_view_OCT.npz')['logits'];oldloo=load(P/'loo_outputs.npz');lc=load(T/'native_LOO_components.npz')
assert np.array_equal(native['ids'],v['ids']) and np.array_equal(native['labels'],v['labels'])
assert np.array_equal(native['single_final'],v['single_logits']) and np.array_equal(native['mean_final'],v['mean_logits'])
oldlookup={(int(i),int(j)):z for i,j,z in zip(oldloo['record_indices'],oldloo['removed_indices'],oldloo['logits'])}
for i,j,z in zip(lc['record_indices'],lc['removed_indices'],lc['final']):assert np.array_equal(z,oldlookup[(int(i),int(j))])
w=load(T/'readout_state.npz');Wo=w['oct_W'].astype(np.float64);bo=w['oct_b'].astype(np.float64);Wc=w['cfp_W'].astype(np.float64);bc=w['cfp_b'].astype(np.float64)
for k,a in w.items():assert np.isfinite(a).all()
if not np.array_equal(native['single_cfp'],native['mean_cfp']):raise RuntimeError('CFP changed')
viewrows=[];recordrows=[];identity=[];errors=[];decompositions=[];Ldetail=[]
looby=defaultdict(list)
for i,j,z in zip(oldloo['record_indices'],oldloo['removed_indices'],oldloo['logits']):looby[int(i)].append((int(j),z))
max64=0.;max_native=0.;native_avg_argmax_diff=0;decompmax=0.
for record in author:
 split=record['split'];rid=record['record_id'];i=index[split][rid];c=cache[split];a,b=map(int,c['offsets'][i:i+2]);h=c['features'][a:b].astype(np.float64);k=len(h);y=int(c['labels'][i]);paths=sorted(record['OCT_paths'])
 q64=h@Wo.T+bo;fmean=h.mean(0)@Wo.T+bo;avg=q64.mean(0);diff=float(np.max(abs(fmean-avg)));max64=max(max64,diff)
 q=views['oct'][a:b].astype(np.float64) if split=='val' else trainnative[a:b].astype(np.float64)
 assert q.shape==(k,4) and np.isfinite(q).all()
 pred=q.argmax(1);vote=Counter(map(int,pred));entropy=float(-sum((n/k)*np.log(n/k) for n in vote.values()))
 pA=int(c['single_logits'][i].argmax());pB=int(c['mean_logits'][i].argmax());pC=int(ab['scores'][i].argmax()) if split=='val' else None
 status='corrected' if pA!=y and pB==y else 'new_error' if pA==y and pB!=y else 'both_correct' if pA==y else 'both_wrong'
 comp=int(np.where(np.arange(4)==y,-np.inf,c['mean_logits'][i]).argmax())
 d=q[:,y]-q[:,comp];d64=q64[:,y]-q64[:,comp];rank_reversals=[]
 for j,l in combinations(range(4),2):
  dd=q[:,j]-q[:,l]
  if dd.min()<0<dd.max():rank_reversals.append([classes[j],classes[l]])
 rr=dict(split=split,record_id=rid,true_class=classes[y],K=k,sorted_OCT_paths=json.dumps(paths),offset_start=a,offset_end=b,
         single_prediction=classes[pA],mean_prediction=classes[pB],ABMIL_prediction=classes[pC] if pC is not None else 'NOT_SAVED_TRAIN',single_correct=pA==y,mean_correct=pB==y,status=status,
         per_image_OCT_predictions=json.dumps([classes[j] for j in pred]),OCT_vote_counts=json.dumps({classes[j]:vote[j] for j in range(4)}),OCT_top1_disagreement=len(vote)>1,OCT_top1_unique=len(vote),OCT_vote_entropy=entropy,
         any_pair_rank_reversal=bool(rank_reversals),pair_rank_reversal_count=len(rank_reversals),reversed_class_pairs=json.dumps(rank_reversals),
         diagnostic_competitor=classes[comp],true_vs_competitor_sign_conflict=bool(d.min()<0<d.max()),true_vs_competitor_min=float(d.min()),true_vs_competitor_max=float(d.max()),true_vs_competitor_std=float(d.std()),
         all_views_support_true_over_competitor=bool(np.all(d>0)),all_views_favor_competitor_over_true=bool(np.all(d<0)),
         mean_OCT_prediction=classes[int(native['mean_oct'][i].argmax())] if split=='val' else 'NOT_SAVED_NATIVE_TRAIN_MEAN',
         CFP_prediction=classes[int(native['mean_cfp'][i].argmax())] if split=='val' else 'NOT_SAVED_TRAIN_CFP',
         route_OCT_weight=float(native['mean_route'][i,1]) if split=='val' else 'NOT_SAVED_TRAIN',
         native_OCT_rounding_gap=float(np.max(abs(native['mean_oct'][i].astype(float)-q.mean(0)))) if split=='val' else 'NOT_SAVED_NATIVE_TRAIN_MEAN',
         float64_affine_identity_max_abs=diff,identical_image_pairs=sum(im[paths[j]]['file_SHA256']==im[paths[l]]['file_SHA256'] for j,l in combinations(range(k),2)),
         exact_feature_pairs=sum(np.array_equal(h[j],h[l]) for j,l in combinations(range(k),2)),
         affine_single_competitor_convex_barrier='NOT_COMPUTED_TRAIN_CFP_MISSING',LOO_prediction_changes=sum(int(z.argmax())!=pB for j,z in looby[i]) if split=='val' else 'NOT_RUN_TRAIN',
         LOO_corrects_mean_error=sum(int(z.argmax())==y for j,z in looby[i]) if split=='val' and pB!=y else 0,
         LOO_harms_mean=sum(int(z.argmax())!=y for j,z in looby[i]) if split=='val' and pB==y else 0)
 for cc in range(4):
  rr.update({f'OCT_logit_min_{cc}':float(q[:,cc].min()),f'OCT_logit_max_{cc}':float(q[:,cc].max()),f'OCT_logit_std_{cc}':float(q[:,cc].std()),f'OCT_centered_logit_std_{cc}':float((q-q.mean(1,keepdims=True))[:,cc].std())})
 if split=='val':
  cf64=cfp[i].astype(np.float64)@Wc.T+bc;barrier=bool(np.all(d64<0) and cf64[y]-cf64[comp]<0)
  rr['affine_single_competitor_convex_barrier']=barrier
  rr['CFP_true_vs_competitor']=float(native['mean_cfp'][i,y]-native['mean_cfp'][i,comp]);rr['mean_OCT_true_vs_competitor']=float(native['mean_oct'][i,y]-native['mean_oct'][i,comp])
  ngap=rr['native_OCT_rounding_gap'];max_native=max(max_native,ngap);native_avg_argmax_diff+=int(q.mean(0).argmax()!=native['mean_oct'][i].argmax())
  identity.append(dict(record_id=rid,K=k,float64_identity_max_abs=diff,native_BF16_mean_head_vs_mean_instance_logits_max_abs=ngap,native_argmax_equal=bool(q.mean(0).argmax()==native['mean_oct'][i].argmax()),warning='real affine identity is exact; BF16 cast/rounding prevents a bitwise equality guarantee'))
 else:identity.append(dict(record_id=rid,K=k,float64_identity_max_abs=diff,native_BF16_mean_head_vs_mean_instance_logits_max_abs='NOT_SAVED_TRAIN',native_argmax_equal='NOT_SAVED_TRAIN',warning='training native mean OCT score not saved; no approximate native output substituted'))
 for j,path in enumerate(paths):
  pp=soft(q[j]);top=np.argsort(q[j])[-2:][::-1];other=int(np.where(np.arange(4)==y,-np.inf,q[j]).argmax())
  row=dict(split=split,record_id=rid,true_class=classes[y],K=k,sorted_index=j,OCT_path=path,feature_SHA256=hashlib.sha256(c['features'][a+j].tobytes()).hexdigest(),OCT_prediction=classes[int(pred[j])],OCT_top2_class=classes[int(top[1])],OCT_top2_logit_margin=float(q[j,top[0]]-q[j,top[1]]),true_logit=float(q[j,y]),strongest_wrong_class=classes[other],true_vs_strongest_wrong_margin=float(q[j,y]-q[j,other]),diagnostic_competitor=classes[comp],true_vs_record_competitor_margin=float(d[j]),source='native original BF16 CUDA Linear on cached768D CLS; no encoder')
  for cc in range(4):row.update({f'OCT_native_logit_{cc}':float(q[j,cc]),f'OCT_native_prob_{cc}':float(pp[cc]),f'OCT_float64_affine_logit_{cc}':float(q64[j,cc]),f'context_fixed_EI_logit_{cc}':float(views['final'][a+j,cc]) if split=='val' else 'NOT_SAVED_TRAIN',f'context_fixed_EI_prob_{cc}':float(soft(views['final'][a+j])[cc]) if split=='val' else 'NOT_SAVED_TRAIN'})
  row['context_fixed_EI_prediction']=classes[int(views['final'][a+j].argmax())] if split=='val' else 'NOT_SAVED_TRAIN'
  row['context_fixed_EI_OCT_route_weight']=float(views['route'][a+j,1]) if split=='val' else 'NOT_SAVED_TRAIN';viewrows.append(row)
 if split=='val':
  # Exact algebraic accounting (up to original FP32 roundoff), not causal attribution.
  c0=native['single_cfp'][i].astype(float);o0=native['single_oct'][i].astype(float);o1=native['mean_oct'][i].astype(float);g0=native['single_route'][i].astype(float);g1=native['mean_route'][i].astype(float)
  feature=g0[1]*(o1-o0);routing=(g1[0]-g0[0])*c0+(g1[1]-g0[1])*o1;observed=v['mean_logits'][i].astype(float)-v['single_logits'][i].astype(float);residual=observed-feature-routing;decompmax=max(decompmax,float(abs(residual).max()))
  dec=dict(record_id=rid,true_class=classes[y],K=k,status=status,diagnostic_competitor=classes[comp],single_OCT_route=float(g0[1]),mean_OCT_route=float(g1[1]),delta_OCT_route=float(g1[1]-g0[1]),observed_true_comp_margin_delta=float(observed[y]-observed[comp]),OCT_score_component=float(feature[y]-feature[comp]),route_component=float(routing[y]-routing[comp]),roundoff_residual=float(residual[y]-residual[comp]),accounting_order='change OCT head score at single route, then change route; algebraic accounting, not training cause')
  for cc in range(4):dec.update({f'delta_final_logit_{cc}':float(observed[cc]),f'OCT_score_term_{cc}':float(feature[cc]),f'route_term_{cc}':float(routing[cc]),f'roundoff_{cc}':float(residual[cc])})
  decompositions.append(dec)
  explanation=[]
  if k==1:explanation.append('K1: no between-instance conflict or equal-weight tradeoff possible')
  if rr['OCT_top1_disagreement']:explanation.append('OCT branch instances disagree in top1')
  else:explanation.append('OCT branch instances agree in top1; different strengths may remain')
  if pB!=y:
   if rr['CFP_prediction']==classes[y] and rr['mean_OCT_prediction']!=classes[y]:explanation.append('CFP correct / mean OCT wrong / final wrong; existing route did not rescue')
   if rr['mean_OCT_prediction']==classes[y]:explanation.append('mean OCT branch correct / final wrong; downstream fusion overrides OCT top1')
   if rr['CFP_prediction']!=classes[y] and rr['mean_OCT_prediction']!=classes[y]:explanation.append('both case-level modality heads wrong')
   if barrier:explanation.append('affine fixed-head convex barrier for true vs final competitor; scalar nonnegative attention alone cannot reverse this pair in exact arithmetic')
  errors.append(dict(record_id=rid,true_class=classes[y],K=k,single_prediction=classes[pA],mean_prediction=classes[pB],ABMIL_prediction=classes[pC],status=status,OCT_per_view_predictions=rr['per_image_OCT_predictions'],OCT_native_per_view_logits=json.dumps(q.tolist()),context_fixed_EI_per_view_predictions=json.dumps([classes[int(z.argmax())] for z in views['final'][a:b]]),mean_OCT_prediction=rr['mean_OCT_prediction'],CFP_prediction=rr['CFP_prediction'],OCT_top1_disagreement=rr['OCT_top1_disagreement'],true_vs_competitor_sign_conflict=rr['true_vs_competitor_sign_conflict'],affine_convex_barrier=barrier,LOO_results=json.dumps([dict(removed_index=j,removed_path=paths[j],prediction=classes[int(z.argmax())],final_logits=z.tolist(),true_prob=float(soft(z)[y])) for j,z in looby[i]]),LOO_prediction_changes=rr['LOO_prediction_changes'],OCT_score_component=dec['OCT_score_component'],route_component=dec['route_component'],explanation='; '.join(explanation),patient_eye_visit='UNKNOWN_NOT_INFERRED'))
 recordrows.append(rr)
# Consistent CSV columns across train/val.
keys=list(dict.fromkeys(k for r in recordrows for k in r));recordrows=[{k:r.get(k,'NOT_SAVED_TRAIN') for k in keys} for r in recordrows]
csvsave('逐记录类别证据.csv',recordrows);csvsave('逐图类别分数.csv',viewrows);csvsave('线性等式与数值精度核验.csv',identity);csvsave('错误变化明细.csv',errors);csvsave('OCT分数与最终路由变化分解.csv',decompositions)
# All92 LOO score/route decomposition using actual saved native components.
for i,j,oo,gg,zz in zip(lc['record_indices'],lc['removed_indices'],lc['oct'],lc['route'],lc['final']):
 i=int(i);j=int(j);y=int(v['labels'][i]);g0=native['mean_route'][i].astype(float);g1=gg.astype(float);o0=native['mean_oct'][i].astype(float);o1=oo.astype(float);cc=native['mean_cfp'][i].astype(float);r=int(np.where(np.arange(4)==y,-np.inf,native['mean_final'][i]).argmax())
 fs=g0[1]*(o1-o0);rt=(g1[0]-g0[0])*cc+(g1[1]-g0[1])*o1;delta=zz.astype(float)-native['mean_final'][i].astype(float)
 Ldetail.append(dict(record_id=str(v['ids'][i]),removed_index=j,true_class=classes[y],competitor_fixed_at_mean=classes[r],mean_prediction=classes[int(native['mean_final'][i].argmax())],LOO_prediction=classes[int(zz.argmax())],observed_margin_delta=float(delta[y]-delta[r]),OCT_score_term=float(fs[y]-fs[r]),route_term=float(rt[y]-rt[r]),roundoff_residual=float((delta-fs-rt)[y]-(delta-fs-rt)[r]),delta_OCT_route=float(g1[1]-g0[1])))
csvsave('逐图移除分数与路由分解.csv',Ldetail)
stats=[]
for split in ('train','val'):
 for multi in (False,True):
  rs=[r for r in recordrows if r['split']==split and (r['K']>1)==multi]
  for state in ('all','correct','wrong'):
   subset=[r for r in rs if state=='all' or r['mean_correct']==(state=='correct')]
   stats.append(dict(split=split,group='multi' if multi else 'single',mean_final_state=state,N=len(subset),top1_disagreement_records=sum(r['OCT_top1_disagreement'] for r in subset),top1_disagreement_rate=sum(r['OCT_top1_disagreement'] for r in subset)/len(subset) if subset else 'NA',true_comp_sign_conflict_records=sum(r['true_vs_competitor_sign_conflict'] for r in subset),any_class_pair_rank_reversal_records=sum(r['any_pair_rank_reversal'] for r in subset),note='training in-sample; validation repeatedly used; descriptive no significance claim'))
csvsave('正确错误与冲突分组统计.csv',stats)
vrr=[r for r in recordrows if r['split']=='val'];wrong=[r for r in vrr if not r['mean_correct']];wrong_multi=[r for r in wrong if r['K']>1]
summary=dict(alignment=align,linear_identity=dict(float64_max_abs=max64,native_BF16_mean_head_vs_average_instance_score_max_abs=max_native,native_mean_head_vs_average_instance_score_argmax_difference_records=native_avg_argmax_diff,validation_native_single_mean_exact=True,all92_LOO_exact=True),
 conflict_stats=stats,mean_wrong_total=len(wrong),mean_wrong_multi=len(wrong_multi),mean_wrong_single=len(wrong)-len(wrong_multi),
 wrong_multi_OCT_disagreement=sum(r['OCT_top1_disagreement'] for r in wrong_multi),wrong_multi_true_pair_sign_conflict=sum(r['true_vs_competitor_sign_conflict'] for r in wrong_multi),wrong_multi_affine_convex_barrier=sum(r['affine_single_competitor_convex_barrier'] for r in wrong_multi),
 wrong_affine_convex_barrier=sum(r['affine_single_competitor_convex_barrier'] for r in wrong),
 val_CFP_correct=int((native['mean_cfp'].argmax(1)==v['labels']).sum()),val_mean_OCT_correct=int((native['mean_oct'].argmax(1)==v['labels']).sum()),val_final_correct=int((native['mean_final'].argmax(1)==v['labels']).sum()),
 mean_OCT_route=dict(min=float(native['mean_route'][:,1].min()),median=float(np.median(native['mean_route'][:,1])),mean=float(native['mean_route'][:,1].mean()),max=float(native['mean_route'][:,1].max())),
 decomposition_max_roundoff=decompmax,wrong_records=[r for r in errors if r['status'] in ['both_wrong','new_error']],changed_records=[r for r in errors if r['status'] in ['corrected','new_error']],LOO_changed_records=[r for r in errors if r['LOO_prediction_changes']>0],training_updates=0,no_new_rule_fitted=True)
save('evidence_summary.json',summary);save('actual_input_files_SHA256.json',inputs)
print(json.dumps({k:summary[k] for k in ['linear_identity','mean_wrong_total','mean_wrong_multi','mean_wrong_single','wrong_multi_OCT_disagreement','wrong_multi_true_pair_sign_conflict','wrong_multi_affine_convex_barrier','wrong_affine_convex_barrier','conflict_stats']},ensure_ascii=False,indent=2))
