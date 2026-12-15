"""Read existing non-Test arrays and historical aggregate Test tables only.
No torch/model, fitting, inference, backward, parameter update or threshold search.
"""
from pathlib import Path
import sys,csv,json,hashlib,time
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
start=time.time();inventory=[]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def remember(path,purpose,expected=None):
    h=sha(path)
    if expected:assert h==expected,str(path)
    inventory.append(dict(path=str(path.resolve()),SHA256=h,purpose=purpose));return path
def jread(path,purpose):return json.loads(remember(path,purpose).read_text(encoding='utf-8-sig'))
def cread(path,purpose):
    with remember(path,purpose).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,z):
    with (P/name).open('x',encoding='utf-8') as f:f.write(z)
def save(name,z):write(name,json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
def cwrite(name,data):
    if not data:return
    with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def load(path,purpose,expected=None):
    remember(path,purpose,expected)
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}

factor=ROOT/'reproduction/ei_current_three_module_factorial_batchfixed_20261116'
fp=jread(factor/'protocol.json','historical ablation training/source boundaries')
old_metrics=cread(factor/'complete_metrics.csv','historical metrics cross-check')
test_path=ROOT/'reproduction/ei_formal_Test_fixed8_20261116/results/complete_metrics.csv'
test=cread(test_path,'HISTORICAL AGGREGATE TABLE ONLY; no Test arrays/labels/features')
test_class=cread(test_path.parent/'per_class_metrics.csv','historical aggregate class support/recall only')
gap=cread(ROOT/'reproduction/ei_dev_Test_gap_diagnostic_20261116/stage_metrics.csv','historical mean-vs-median aggregate evidence only')
newdir=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
new_metrics=cread(newdir/'verified_download/诊断总体指标.csv','new fit488-only upstream existing heldout summary')
prior=ROOT/'reproduction/ei_msra_train_holdout_gain_audit_20261116'
prior_completion=jread(prior/'完成状态与自审.json','previous module1 audit status')
remember(prior/'MSRA训练侧与留出侧收益诊断报告.md','previous module1 report; do not overgeneralize across upstreams')
npz_path=ROOT/'reproduction/ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download/MSRA_OFF_train610.npz'
raw=load(npz_path,'old upstream TRAIN ONLY, native mean and centered-median outputs',fp['source_SHA256'][str(npz_path)])
assert len(set(raw['ids']))==610 and raw['native_mean_logits'].shape==(610,4)
assert raw['offsets'].shape==(611,) and np.all(np.diff(raw['offsets'])==raw['counts'])
aggregate=[];perclass=[];changes=[];gates=[];edge_rows=[]
metric_keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
def collect(context,condition,score,labels,ids,base,provenance):
    met=evaluate(score,labels)['metrics']['softmax'];bp=base.argmax(1);pred=score.argmax(1)
    good=(bp!=labels)&(pred==labels);bad=(bp==labels)&(pred!=labels)
    aggregate.append(dict(context=context,condition=condition,N=len(labels),correct=int((pred==labels).sum()),**{k:met[k] for k in metric_keys},corrected_vs_EI=int(good.sum()),new_errors_vs_EI=int(bad.sum()),prediction_changes_vs_EI=int((bp!=pred).sum()),evidence=provenance))
    for c,name in enumerate(CLASS_NAMES):
        mask=labels==c
        perclass.append(dict(context=context,condition=condition,class_name=name,N=int(mask.sum()),AP=met['class_AP'][c],AUC=met['class_AUC'][c],Precision=met['class_precision'][c],Recall=met['recall'][c],F1=met['class_F1'][c],corrected_vs_EI=int(good[mask].sum()),new_errors_vs_EI=int(bad[mask].sum()),confusion_row=json.dumps(met['confusion_matrix'][c])))
    for i,rid in enumerate(ids):
        changes.append(dict(context=context,condition=condition,record_id=str(rid),true_class=CLASS_NAMES[labels[i]],EI_prediction=CLASS_NAMES[bp[i]],condition_prediction=CLASS_NAMES[pred[i]],corrected=bool(good[i]),new_error=bool(bad[i]),prediction_changed=bool(bp[i]!=pred[i]),EI_logits=json.dumps(base[i].tolist()),condition_logits=json.dumps(score[i].tolist())))
    return met

id_index={v:i for i,v in enumerate(raw['ids'])}
for subset in ['fit488','internal122']:
    a=load(factor/f'{subset}_all8_predictions.npz','old upstream non-Test ablation arrays')
    ix=np.array([id_index[v] for v in a['record_ids']]);y=a['labels']
    assert np.array_equal(raw['labels'][ix],y)
    assert np.array_equal(raw['single_logits'][ix],a['M000_logits'])
    assert np.array_equal(raw['baseline_logits'][ix],a['M010_logits'])
    gates.append(dict(subset=subset,ids_labels_exact=True,EI_single_exact=True,M2_median_exact=True,N=len(y)))
    context='OLD610_UPSTREAM_'+subset
    candidates={'EI':a['M000_logits'],'EI_plus_mean_only':raw['native_mean_logits'][ix],'EI_plus_M2_mean_median':a['M010_logits'],'EI_plus_M3':a['M001_logits'],'EI_plus_M2_M3':a['M011_logits']}
    for name,score in candidates.items():
        met=collect(context,name,score,y,a['record_ids'],a['M000_logits'],'RECOMPUTED_FROM_EXISTING_NON_TEST_ARRAYS')
        arm={'EI':'M000','EI_plus_M2_mean_median':'M010','EI_plus_M3':'M001','EI_plus_M2_M3':'M011'}.get(name)
        if arm:
            old=next(r for r in old_metrics if r['subset']==subset and r['arm']==arm)
            assert int(old['correct'])==int((score.argmax(1)==y).sum())
            assert max(abs(float(old[k])-met[k]) for k in metric_keys)<1e-12
    for before,after in [('EI','EI_plus_mean_only'),('EI_plus_mean_only','EI_plus_M2_mean_median'),('EI','EI_plus_M3'),('EI_plus_M2_mean_median','EI_plus_M2_M3')]:
        x=candidates[before];z=candidates[after];xm=evaluate(x,y)['metrics']['softmax'];zm=evaluate(z,y)['metrics']['softmax']
        edge_rows.append(dict(context=context,before=before,after=after,corrected=int(((x.argmax(1)!=y)&(z.argmax(1)==y)).sum()),new_errors=int(((x.argmax(1)==y)&(z.argmax(1)!=y)).sum()),net_correct=int((z.argmax(1)==y).sum()-(x.argmax(1)==y).sum()),mAP_change_pp=100*(zm['mAP']-xm['mAP']),Macro_F1_change_pp=100*(zm['F1']-xm['F1'])))

# Historical Test: never reopen raw predictions or labels, never run evaluation.
for arm,name in [('M000','EI'),('M010','EI_plus_M2_mean_median'),('M001','EI_plus_M3'),('M011','EI_plus_M2_M3')]:
    r=next(x for x in test if x['arm']==arm)
    aggregate.append(dict(context='OLD610_UPSTREAM_HISTORICAL_TEST_AGGREGATES',condition=name,N=int(r['records']),correct=int(r['correct']),**{k:float(r[k]) for k in metric_keys},corrected_vs_EI=int(r['corrected_vs_EI']),new_errors_vs_EI=int(r['new_errors_vs_EI']),prediction_changes_vs_EI='NOT_RECOMPUTED',evidence='READ_PREVIOUS_AGGREGATE_ONLY_NOT_A_NEW_TEST_EVALUATION'))

base=next(x for x in new_metrics if x['condition']=='new_EI_single')
for r in new_metrics:
    aggregate.append(dict(context='NEW488_ONLY_UPSTREAM_HELDOUT122_SUMMARY',condition=r['condition'],N=int(r['n']),correct=int(r['correct']),**{k:float(r[k]) for k in metric_keys},corrected_vs_EI='NOT_RECOMPUTED',new_errors_vs_EI='NOT_RECOMPUTED',prediction_changes_vs_EI='NOT_RECOMPUTED',evidence='EXISTING_NEW_UPSTREAM_AGGREGATE; mean/median HERE STILL INCLUDE_MSRA'))

cache=load(newdir/'verified_download/heldout122_outputs.npz','new non-Test cache key availability audit only')
availability=[dict(item='NEW488 upstream EI only',status='AVAILABLE',reason='new_EI_single'),dict(item='NEW488 upstream EI + mean without MSRA',status='NOT_AVAILABLE',reason='No saved MSRA-off all-candidate feature/output path; MSRA-on features are not a substitute'),dict(item='NEW488 upstream EI + mean + median without MSRA',status='NOT_AVAILABLE',reason='Same missing MSRA-off all-candidate path'),dict(item='NEW488 upstream M3 trained without MSRA',status='NOT_AVAILABLE',reason='Historical M3 trained in OLD610 upstream; not transferable evidence'),dict(item='OLD610 historical Test mean-only without MSRA',status='NOT_AVAILABLE_AS_AGGREGATE',reason='Fixed eight arms bundle mean+median; do not reopen Test arrays to create an extra condition')]
assert 'new_EI_mean' not in cache and 'new_EI_median' not in cache
cwrite('无MSRA条件现有指标.csv',aggregate);cwrite('无MSRA条件逐类指标.csv',perclass);cwrite('训练池逐记录变化.csv',changes);cwrite('训练池分阶段收益.csv',edge_rows);cwrite('缺失证据与最小补齐条件.csv',availability)
save('记录与端点核验.json',dict(status='PASS_EXISTING_NON_TEST_ARRAY_RECOMPUTATION',checks=gates,Test='aggregate tables only, no arrays/labels/images/features/predictions',new_context='Not pooled with historical upstream',original_files_unchanged=True))
for i in inventory:assert sha(i['path'])==i['SHA256'],i['path']
cwrite('输入来源SHA256.csv',inventory)
save('analysis_complete.json',dict(state='COMPLETE_EXISTING_EVIDENCE_REVIEW',seconds=time.time()-start,original_inputs_unchanged=True,model_forward_calls=0,training_steps=0,backward_calls=0,Test_raw_access=False,Test_aggregate_summary_access=True,no_weight_selection=True,no_automatic_followup=True))
print(json.dumps(dict(metrics=aggregate,stage_edges=edge_rows,availability=availability),ensure_ascii=True,indent=2))
