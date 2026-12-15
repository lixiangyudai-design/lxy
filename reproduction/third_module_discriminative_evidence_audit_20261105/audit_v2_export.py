from pathlib import Path
import csv,datetime,hashlib,importlib.util,json
from collections import Counter
import numpy as np
BASE=Path(__file__).resolve().parent;P=BASE.parent;H=BASE/'verified_analysis';H.mkdir(exist_ok=False);READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
read(BASE/'protocol.json');S=P/'lmf_integration_zero_train_20261104/verified_download';L=P/'lmf_mlp_paired_screen_20261104';C=P/'cmsa_fusion_preservation_control_20261105'
train=arr(S/'paired_train_CLS.npz');val=arr(S/'paired_val_CLS.npz');repro=arr(S/'baseline_reproduction.npz');prov=read(S/'feature_provenance.json');feature_manifest=read(L/'input_manifest.json');lmf_complete=read(L/'verified_download/completed.json');lmf_delivery=read(L/'verified_download/remote_delivery_manifest.json');ref=arr(P/'cmsa_frozen_ei_equivalence_20261105/server24498_payload/reference_live_outputs.npz');current=arr(C/'verified_download/A_FINAL_CE_validation_step0000.npz');frozen=read(C/'verified_download/frozen_state_check.json')
assert prov['model_state_sha256']==frozen['original_before']==frozen['original_after']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
assert all(np.array_equal(val[k],ref[k]) and np.array_equal(current[k],ref[k]) for k in ['ids','labels']) and np.array_equal(current['logits'],ref['median'])
assert np.array_equal(repro['ids'],ref['ids']) and np.array_equal(repro['labels'],ref['labels']) and np.array_equal(repro['single'],ref['single']) and np.array_equal(repro['mean'],ref['mean'])
for local in [S/'paired_train_CLS.npz',S/'paired_val_CLS.npz']:
 matches=[v for k,v in feature_manifest.items() if k.endswith('/'+local.name)];assert matches==[sha(local)]
official_train=P.parent/'datasplit/mmc-amd_train_balance/anno.txt';official_val=P.parent/'datasplit/mmc-amd_val/anno.txt';READS[str(official_train)]=sha(official_train);READS[str(official_val)]=sha(official_val)
mapping=read(P.parent/'datasplit/mapping_mmc-amd.json');tl=[r.split('\t') for r in official_train.read_text().splitlines()];vl=[r.split('\t') for r in official_val.read_text().splitlines()];tu=dict(tl)
assert len(tu)==610 and len(train['ids'])==610 and len(set(train['ids']))==610 and set(train['ids'])==set(tu) and not set(train['ids'])&set(val['ids'])
assert all(mapping[tu[str(rid)]]==int(y) for rid,y in zip(train['ids'],train['labels'])) and [r for r,y in vl]==val['ids'].tolist() and [mapping[y] for r,y in vl]==val['labels'].tolist()
pack=arr(P/'ei_median_method_difference_audit_20261105/input_pack.npz');robust=arr(P/'ei_oct_centered_median_offline_20261104/median_offline_outputs.npz')
assert all(np.array_equal(pack[k],ref[k]) and np.array_equal(robust[k],ref[k]) for k in ['ids','labels']) and np.array_equal(robust['median'],ref['median']) and np.array_equal(val['cfp'],pack['cfp_cls'])
y=ref['labels'];pred=ref['median'].argmax(1);errors=np.flatnonzero(pred!=y);assert len(errors)==9
cfp=pack['mean_cfp'];oct=robust['median_OCT_scores'];classes=['no_amd','dry_amd','pcv','wet_amd'];cases=[]
for i in errors:
 barrier=[c for c in range(4) if c!=y[i] and cfp[i,y[i]]<cfp[i,c] and oct[i,y[i]]<oct[i,c]]
 cases.append(dict(id=str(ref['ids'][i]),true_class=classes[int(y[i])],K=int(ref['counts'][i]),CFP_prediction=classes[int(cfp[i].argmax())],OCT_prediction=classes[int(oct[i].argmax())],final_prediction=classes[int(pred[i])],CFP_correct=bool(cfp[i].argmax()==y[i]),OCT_correct=bool(oct[i].argmax()==y[i]),shared_negative_competitors=';'.join(classes[c] for c in barrier)))
assert sum(x['CFP_correct'] and not x['OCT_correct'] for x in cases)==3 and sum(not x['CFP_correct'] and not x['OCT_correct'] for x in cases)==6 and sum(bool(x['shared_negative_competitors']) for x in cases)==4
write('当前九例错误复核.csv',cases)
selected={'LMF441':(L/'verified_download/LMF/validation_step0441.npz','CURRENT_MEAN_CLS'),'MLP294':(L/'verified_download/MLP/validation_step0294.npz','CURRENT_MEAN_CLS'),'DeMo_D2_735':(P/'demo_gate_readout_adaptation_20261022/verified_download/run/D2/validation_step0735.npz','SORTED_FIRST_OCT_DIFFERENT_INPUT'),'DeMo_D0':(P/'demo_gate_readout_adaptation_20261022/verified_download/run/D0/validation_step0000.npz','SORTED_FIRST_OCT_DIFFERENT_INPUT')}
spec=importlib.util.spec_from_file_location('metrics',P/'demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
prediction_rows=[];summary=[];qualification=[]
for name,(path,qual) in selected.items():
 if not path.is_file():qualification.append(dict(model=name,path=str(path),status='NOT_AVAILABLE',basis=qual));continue
 z=arr(path);assert np.array_equal(z['ids'],ref['ids']) and np.array_equal(z['labels'],y);scores=z['scores'];q=scores.argmax(1);m=mm.evaluate(scores,y)['metrics']['softmax']
 if name.startswith('LMF') or name.startswith('MLP'):
  group='LMF' if name.startswith('LMF') else 'MLP';assert lmf_complete['groups'][group]['selected_step']==(441 if group=='LMF' else 294)
  matches=[v['sha256'] for k,v in lmf_delivery['files'].items() if k.endswith(group+'/'+path.name)];assert matches==[sha(path)]
  assert abs(m['mAP']-lmf_complete['groups'][group]['best']['metrics']['mAP'])<1e-12
 qualification.append(dict(model=name,path=str(path),status='ALIGNED_PREDICTIONS',basis=qual))
 summary.append(dict(model=name,input_qualification=qual,correct=int((q==y).sum()),mAP=100*m['mAP'],mAUC=100*m['mAUC'],MacroF1=100*m['F1'],corrected_current_errors=int(((pred!=y)&(q==y)).sum()),new_errors=int(((pred==y)&(q!=y)).sum()),corrected_shared_negative_cases=int(sum(bool(case['shared_negative_competitors']) and q[i]==y[i] for i,case in zip(errors,cases)))))
 for i,rid in enumerate(ref['ids']):prediction_rows.append(dict(model=name,input_qualification=qual,id=str(rid),true_class=classes[int(y[i])],current_prediction=classes[int(pred[i])],head_prediction=classes[int(q[i])],corrected=bool(pred[i]!=y[i] and q[i]==y[i]),new_error=bool(pred[i]==y[i] and q[i]!=y[i]),current_error=bool(pred[i]!=y[i])))
write('历史读出完整取舍.csv',summary);write('历史读出逐样本对照.csv',prediction_rows);write('预测来源资格.csv',qualification)
# Descriptive geometry: no classifier fitted, no new predicted labels produced.
views={'CFP':('cfp',),'OCT_MEAN':('oct_mean',),'CONCAT_RAW_CLS':('cfp','oct_mean')};geometry=[];geo_summary=[]
for name,keys in views.items():
 tr=np.concatenate([train[k] for k in keys],1).astype(np.float64);va=np.concatenate([val[k] for k in keys],1).astype(np.float64)
 assert np.isfinite(tr).all() and np.isfinite(va).all() and (np.linalg.norm(tr,axis=1)>0).all() and (np.linalg.norm(va,axis=1)>0).all()
 tr=tr/np.linalg.norm(tr,axis=1,keepdims=True);va=va/np.linalg.norm(va,axis=1,keepdims=True);sim=va@tr.T
 for i,rid in enumerate(val['ids']):
  order=np.argsort(-sim[i],kind='stable');same=train['labels']==y[i];same_best=float(sim[i,same].max());other_best=float(sim[i,~same].max());first_same_rank=int(np.flatnonzero(train['labels'][order]==y[i])[0])+1
  row=dict(view=name,id=str(rid),true_class=classes[int(y[i])],current_error=bool(pred[i]!=y[i]),same_class_train_records=int(same.sum()),best_same_cosine=same_best,best_other_cosine=other_best,same_minus_other=same_best-other_best,first_same_class_rank=first_same_rank)
  for j in range(3):idx=int(order[j]);row[f'neighbor{j+1}_id']=str(train['ids'][idx]);row[f'neighbor{j+1}_label']=classes[int(train['labels'][idx])];row[f'neighbor{j+1}_cosine']=float(sim[i,idx])
  geometry.append(row)
 for cls in range(4):
  for status in ['correct','wrong']:
   rows=[r for r in geometry if r['view']==name and r['true_class']==classes[cls] and r['current_error']==(status=='wrong')]
   if rows:geo_summary.append(dict(view=name,true_class=classes[cls],current_status=status,N=len(rows),same_records=int((train['labels']==cls).sum()),median_same_minus_other=float(np.median([r['same_minus_other'] for r in rows])),same_closer_count=sum(r['same_minus_other']>0 for r in rows),first_same_rank_median=float(np.median([r['first_same_class_rank'] for r in rows]))))
write('现有特征类别邻域_全部79例.csv',geometry);write('类别邻域描述统计.csv',geo_summary);write('九例错误类别邻域.csv',[r for r in geometry if r['current_error']])
fit_rows=[]
for group in ['LMF','MLP']:
 g=lmf_complete['groups'][group]
 for tag,key in [('selected','best'),('final','endpoint')]:
  v=g[key];fit_rows.append(dict(model=group,point=tag,step=v['step'],train_unique_correct=v['train_unique_correct'],train_N=610,train_loss=v['train_unique_loss'],val_correct=v['correct'],val_N=79,val_loss=v['val_loss']))
write('训练与验证差距.csv',fit_rows)
source_counts={classes[k]:int((train['labels']==k).sum()) for k in range(4)}
output=dict(time=datetime.datetime.now().astimezone().isoformat(),current_errors=cases,historical_heads=summary,training_fit=fit_rows,train_unique_counts=source_counts,geometry_summary=geo_summary,error_geometry=[{k:v for k,v in r.items() if not k.startswith('neighbor')} for r in geometry if r['current_error']],qualification=qualification,no_training=True,no_forward=True,no_Test=True,limits=['No independent feature insufficiency proof from failed heads','Different DeMo image strategy prevents pure current-CLS readout inference','Neighborhood arithmetic is descriptive, count-biased, not an evaluated classifier or a fitted routing rule'])
save('audit_results.json',output);save('input_SHA256.json',READS)
assert all(sha(path)==v for path,v in READS.items())
print(json.dumps(dict(heads=summary,fit=fit_rows,counts=source_counts,error_geometry=output['error_geometry']),ensure_ascii=True))
