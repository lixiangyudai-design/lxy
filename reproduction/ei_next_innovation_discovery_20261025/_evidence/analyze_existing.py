"""Read saved train/val metadata and native outputs only; no model construction."""
from pathlib import Path
import json, csv, hashlib, importlib.util, datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).parent
REP=ROOT/'reproduction'
DEP=REP/'ei_oct_deep_evidence_audit_20261025'
LAY=REP/'ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
inputs={}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    return p
def dump(n,x): (OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def write(n,rows):
    with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(p): return json.loads(read(p).read_text(encoding='utf-8-sig'))
manifest=js(DEP/'readout_result_SHA256.json')
for n in ['native_val_components.npz','head_export_receipt.json','readout_state.npz']:
    assert sha(read(DEP/n))==manifest[n],n
lm=js(LAY/'server_result_SHA256.json')
for n in ['val_per_OCT_CLS.npz','train_per_OCT_CLS.npz','full_metrics.json','source_checks.json']:
    assert sha(read(LAY/n))==lm[n],n
z=np.load(read(DEP/'native_val_components.npz'),allow_pickle=False)
v=np.load(read(LAY/'val_per_OCT_CLS.npz'),allow_pickle=False)
t=np.load(read(LAY/'train_per_OCT_CLS.npz'),allow_pickle=False)
assert np.array_equal(z['ids'],v['ids']) and np.array_equal(z['labels'],v['labels'])
assert np.array_equal(z['mean_final'],v['mean_logits']) and np.array_equal(z['single_final'],v['single_logits'])
# Exact annotation relation. Do not inspect other splits or any images.
ann=read(ROOT/'datasplit/mmc-amd_val/anno.txt').read_text(encoding='utf-8-sig').splitlines()
ann_train=read(ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text(encoding='utf-8-sig').splitlines()
class_names=['no_amd','dry_amd','pcv','wet_amd']
va=[a.rsplit('\t',1) for a in ann]
tr=[a.rsplit('\t',1) for a in ann_train]
assert [a[0] for a in va]==v['ids'].tolist()
assert [class_names.index(a[1]) for a in va]==v['labels'].tolist()
unique_train={a[0]:class_names.index(a[1]) for a in tr}
assert len(unique_train)==610 and set(unique_train)==set(t['ids'].tolist())
assert [unique_train[a] for a in t['ids']]==t['labels'].tolist()
dump('annotation_schema.json',{'val_first_line':ann[0],'train_first_line':ann_train[0], 'val_lines':len(ann),'balanced_train_lines':len(ann_train)})
ids=z['ids'];y=z['labels']; names=['no_amd','dry_amd','pcv','wet_amd'];N=len(y)
assert N==79 and len(t['labels'])==610
cf=z['mean_cfp'].astype('float64');oc=z['mean_oct'].astype('float64');g=z['mean_route'].astype('float64');final=z['mean_final'].astype('float64')
assert cf.shape==oc.shape==final.shape==(79,4) and g.shape==(79,2)
assert np.all(np.isfinite(final)) and np.all(g>=0) and np.max(np.abs(g.sum(1)-1))<1e-6
predf=cf.argmax(1);predo=oc.argmax(1);pred=final.argmax(1)
cok=predf==y;ook=predo==y;fok=pred==y
def soft(a):
    e=np.exp(a-a.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
pc=soft(cf);po=soft(oc);pf=soft(final)
# Diagnostic only: compute existing source formula on saved validation heads.
# These are NOT the historical training targets, and not a new deployable rule.
ce_c=np.logaddexp.reduce(cf,axis=1)-cf[np.arange(N),y]
ce_o=np.logaddexp.reduce(oc,axis=1)-oc[np.arange(N),y]
source_target=np.argmin(np.stack([ce_c,ce_o*.001],1),1)
groups=[]
for c,cn in enumerate(names):
    m=y==c
    groups.append(dict(group=cn,N=int(m.sum()),CFP_correct=int((m&cok).sum()),OCT_correct=int((m&ook).sum()),final_correct=int((m&fok).sum()),CFP_only_correct=int((m&cok&~ook).sum()),OCT_only_correct=int((m&ook&~cok).sum()),both_wrong=int((m&~cok&~ook).sum()),OCT_weight_mean=float(g[m,1].mean()),OCT_weight_min=float(g[m,1].min()),OCT_weight_max=float(g[m,1].max()),source_formula_OCT_targets=int((m&(source_target==1)).sum())))
rows=[]
for i in range(N):
    wrong=np.where(np.arange(4)==y[i],-np.inf,final[i]).argmax()
    mc=float(cf[i,y[i]]-cf[i,wrong]);mo=float(oc[i,y[i]]-oc[i,wrong])
    row=dict(id=str(ids[i]),label=names[y[i]],K=int(v['candidate_counts'][i]),CFP_pred=names[predf[i]],OCT_pred=names[predo[i]],final_pred=names[pred[i]],CFP_correct=bool(cok[i]),OCT_correct=bool(ook[i]),final_correct=bool(fok[i]),CFP_weight=float(g[i,0]),OCT_weight=float(g[i,1]),strongest_final_wrong=names[wrong],CFP_true_vs_wrong=mc,OCT_true_vs_wrong=mo,weighted_CFP_margin=float(g[i,0]*mc),weighted_OCT_margin=float(g[i,1]*mo),final_true_vs_wrong=float(final[i,y[i]]-final[i,wrong]),both_negative_against_same_competitor=bool(mc<0 and mo<0),CFP_CE=float(ce_c[i]),OCT_CE=float(ce_o[i]),source_prior_formula_target=names[0] if False else ['CFP','OCT'][source_target[i]])
    for c,cn in enumerate(names):
        row['CFP_logit_'+cn]=float(cf[i,c]);row['OCT_logit_'+cn]=float(oc[i,c]);row['final_logit_'+cn]=float(final[i,c]);row['CFP_prob_'+cn]=float(pc[i,c]);row['OCT_prob_'+cn]=float(po[i,c]);row['final_prob_'+cn]=float(pf[i,c])
    rows.append(row)
write('per_record_existing_evidence.csv',rows);write('classwise_existing_evidence.csv',groups)
metric=read(REP/'demo_metric_audit_20261022/single_label_metrics.py')
sp=importlib.util.spec_from_file_location('saved_metric',metric);mm=importlib.util.module_from_spec(sp);sp.loader.exec_module(mm)
ms=mm.evaluate(final,y)['metrics']['softmax']
assert int(fok.sum())==69 and abs(ms['mAP']-.9433799497617539)<1e-12
states=np.load(DEP/'readout_state.npz',allow_pickle=False)
sourcefiles=['nets/ei_fusion.py','nets/processor.py','nets/base_net.py','nets/models.py','data/dataset.py','screen.py','reproduction/smsa_patch_adapter.py','reproduction/smsa_frozen_repair.py','reproduction/smsa_frozen_seed0_20261019.py','reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py','reproduction/ei_oct_abmil_single_screen_20261025/screen.py','reproduction/ei_oct_abmil_single_screen_20261025/actual_runtime_config_snapshot.json','reproduction/ei_oct_abmil_single_screen_20261025/run_config.json']
for n in sourcefiles:
    if (ROOT/n).exists(): read(ROOT/n)
    else: inputs[n]='NOT_AVAILABLE'
source_receipt=js(LAY/'source_checks.json')
for n,expected in source_receipt['source_SHA256'].items():
    if n in inputs: assert inputs[n]==expected,n
dump('existing_evidence_summary.json',dict(time=datetime.datetime.now().astimezone().isoformat(),schema={k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files},alignment_exact=True,mean_metrics=ms,branch_correct={'CFP':int(cok.sum()),'OCT':int(ook.sum()),'final':int(fok.sum()),'both_correct':int((cok&ook).sum()),'CFP_only':int((cok&~ook).sum()),'OCT_only':int((ook&~cok).sum()),'both_wrong':int((~cok&~ook).sum())},OCT_correct_preserved=int((ook&fok).sum()),CFP_only_recovered=int((cok&~ook&fok).sum()),CFP_only_not_recovered=int((cok&~ook&~fok).sum()),OCT_weight_quantiles=np.quantile(g[:,1],[0,.25,.5,.75,1]).tolist(),source_formula_diagnostic={'OCT_targets':int((source_target==1).sum()),'CFP_targets':int((source_target==0).sum()),'CFP_only_correct_but_OCT_target':int((cok&~ook&(source_target==1)).sum()),'note':'Posthoc application of existing training target formula to saved val logits; NOT actual historical train targets; no rule fitted or intervention.'},classwise=groups,both_branch_negative_common_competitor_errors=[r['id'] for r in rows if not r['final_correct'] and r['both_negative_against_same_competitor']],head_state_shapes={k:list(states[k].shape) for k in states.files},counts_train=np.bincount(t['labels'],minlength=4).tolist(),counts_val=np.bincount(y,minlength=4).tolist(),missing={'training_native_CFP_and_router':'NOT_AVAILABLE','full_parameter_gradient_statistics':'NOT_AVAILABLE','honest_train_OOF_both_branches':'NOT_AVAILABLE','patient_eye_visit_mapping':'NOT_AVAILABLE','spatial_lesion_reference':'NOT_AVAILABLE'},model_forward_calls=0,backward_calls=0,optimizer_created=False,Test_access=False))
dump('input_sha256.json',inputs)
print(json.dumps({'branches':{'cfp':int(cok.sum()),'oct':int(ook.sum()),'final':int(fok.sum())},'groups':groups,'source_formula_OCT':int((source_target==1).sum()),'errors':[r for r in rows if not r['final_correct']]},ensure_ascii=False))
