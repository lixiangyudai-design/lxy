import json,csv,hashlib,tarfile,re,sys
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'reproduction/demo_gate_readout_adaptation_20261022';D=OLD/'verified_download'
sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.shared_gate_control_20261019 import tensor_hash
READS={}
def sha(p):
 p=Path(p);h=hashlib.sha256(p.read_bytes()).hexdigest();READS[str(p)]=h;return h
def js(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def npz(p):sha(p);return np.load(p,allow_pickle=False)
def pt(p):sha(p);return torch.load(p,map_location='cpu',weights_only=True)
def save(n,x):
 with (P/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rs):
 with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
assert sha(P/'capture_export.tar.gz')=='7e0d99c8ba5eb843aa86a228dc8b8732c467783487637dffb356b7e707fa7f35'
with tarfile.open(P/'capture_export.tar.gz') as t:
 for m in t.getmembers():
  assert m.isfile() and Path(m.name).name==m.name
  with (P/m.name).open('xb') as f:f.write(t.extractfile(m).read())
receipt=js(P/'capture_receipt.json');assert sha(P/'captured.npz')==receipt['captured_sha256']
a=npz(P/'captured.npz');y=a['labels'];ids=a['ids'];g0=a['D0_gates'].astype(float);g2=a['D2_gates'].astype(float);delta=g2-g0
base=pt(ROOT/'reproduction/demo_paired_screen_20261022/verified_download/run/demo/best_head.pt')['state_dict'];ck=pt(D/'run/D2/best_mAP.pt')
assert ck['iteration']==735 and sha(D/'run/D2/best_mAP.pt')==receipt['D2_checkpoint_SHA256']
row=js(D/'run/D2/validation_step0735.json');assert tensor_hash(ck['state_dict'].items())==row['state_sha256']
changed={k:float((ck['state_dict'][k]-t).norm()) for k,t in base.items() if not torch.equal(t,ck['state_dict'][k])}
assert set(changed)=={'reduce.0.weight','reduce.0.bias','gate_q.weight','gate_k.weight'}
for oldname,newname in [('D0','D0/validation_step0000.npz'),('D2','D2/validation_step0735.npz')]:
 history=npz(D/'run'/newname);assert np.array_equal(a[oldname+'_scores'],history['scores']) and np.array_equal(a[oldname+'_gates'],history['gates'])
 assert np.array_equal(ids,history['ids']) and np.array_equal(y,history['labels'])
 assert np.allclose(a[oldname+'_fused'],(a['experts']*a[oldname+'_gates'][:,:,None]).reshape(79,192),atol=0,rtol=0)
 assert np.allclose(a[oldname+'_gates'].sum(1),1,atol=2e-7,rtol=0)
pred={n:a[n+'_scores'].argmax(1) for n in ['D0','D2','EI']}
metrics={n:evaluate(a[n+'_scores'],y)['metrics']['softmax'] for n in pred}
prob={}
for n in pred:
 z=a[n+'_scores'].astype(float);e=np.exp(z-z.max(1,keepdims=True));prob[n]=e/e.sum(1,keepdims=True)
fix=(pred['D0']!=y)&(pred['D2']==y);harm=(pred['D0']==y)&(pred['D2']!=y);ei_harm=(pred['EI']==y)&(pred['D2']!=y)
focus=np.isin(y,[1,2])&(pred['D0']==3)
scopes={'all':np.ones(79,dtype=bool),'D2_fixes':fix,'both_wrong':(pred['D0']!=y)&(pred['D2']!=y),'both_correct':(pred['D0']==y)&(pred['D2']==y),'new_errors_vs_EI':ei_harm,'known18':focus,'dry_to_wet_original':(y==1)&(pred['D0']==3),'PCV_to_wet_original':(y==2)&(pred['D0']==3)}
for c,n in enumerate(CLASS_NAMES):scopes['true_'+n]=y==c
def describe(x):return {'mean':np.asarray(x).mean(0).tolist(),'sample_SD':np.asarray(x).std(0,ddof=1).tolist(),'min':np.asarray(x).min(0).tolist(),'max':np.asarray(x).max(0).tolist()}
stats={};gate_rows=[];samples=[];contribution_rows=[];sample_details=[]
dc=a['D2_contributions']-a['D0_contributions']
votes=np.array([dc[i,:,int(y[i])]-dc[i,:,3] for i in range(79)])
for name,mask in scopes.items():
 if not mask.any():continue
 st={'n':int(mask.sum()),'D0':describe(g0[mask]),'D2':describe(g2[mask]),'delta':describe(delta[mask]),'mean_delta_true_minus_wet_group_contribution':votes[mask].mean(0).tolist()};stats[name]=st
 for j,g in enumerate(['CFP','OCT','Joint']):gate_rows.append({'scope':name,'n':st['n'],'group':g,'D0_mean':st['D0']['mean'][j],'D2_mean':st['D2']['mean'][j],'delta_mean':st['delta']['mean'][j],'delta_SD':st['delta']['sample_SD'][j],'delta_min':st['delta']['min'][j],'delta_max':st['delta']['max'][j]})
for i,id_ in enumerate(ids):
 row={'ID':str(id_),'true':CLASS_NAMES[int(y[i])],**{n+'_pred':CLASS_NAMES[int(pred[n][i])] for n in pred},'fix_DeMo':bool(fix[i]),'harm_DeMo':bool(harm[i]),'fix_EI':bool(pred['EI'][i]!=y[i] and pred['D2'][i]==y[i]),'harm_EI':bool(ei_harm[i]),'both_DeMo_D2_wrong':bool(pred['D0'][i]!=y[i] and pred['D2'][i]!=y[i]),'known18':bool(focus[i]),'prediction_unchanged':bool(pred['D0'][i]==pred['D2'][i])}
 for n in pred:
  ordered=np.sort(prob[n][i]);scores=a[n+'_scores'][i].astype(float);wrong=scores.copy();wrong[int(y[i])]=-np.inf
  row[n+'_top2_probability_margin']=float(ordered[-1]-ordered[-2]);row[n+'_true_minus_best_wrong_logit']=float(scores[int(y[i])]-wrong.max())
  for c,cl in enumerate(CLASS_NAMES):row[n+'_logit_'+cl]=float(scores[c]);row[n+'_prob_'+cl]=float(prob[n][i,c])
 for j,g in enumerate(['CFP','OCT','Joint']):
  row['D0_gate_'+g]=float(g0[i,j]);row['D2_gate_'+g]=float(g2[i,j]);row['delta_gate_'+g]=float(delta[i,j])
  # Original gate is the effective expert coefficient: no additional reweighting.
  row['D0_effective_coefficient_'+g]=float(g0[i,j]);row['D2_effective_coefficient_'+g]=float(g2[i,j])
  f0=a['D0_fused'][i].reshape(3,64)[j];f2=a['D2_fused'][i].reshape(3,64)[j]
  row['D0_fused_norm_'+g]=float(np.linalg.norm(f0));row['D2_fused_norm_'+g]=float(np.linalg.norm(f2));row['delta_fused_norm_'+g]=float(np.linalg.norm(f2-f0))
  row['delta_true_minus_wet_vote_'+g]=float(votes[i,j])
  for c,cl in enumerate(CLASS_NAMES):contribution_rows.append({'ID':str(id_),'true':CLASS_NAMES[int(y[i])],'group':g,'class':cl,'D0_logit_contribution_before_output_rounding':float(a['D0_contributions'][i,j,c]),'D2_logit_contribution_before_output_rounding':float(a['D2_contributions'][i,j,c]),'delta':float(dc[i,j,c])})
 row['relative_fused_change']=float(np.linalg.norm(a['D2_fused'][i]-a['D0_fused'][i])/max(np.linalg.norm(a['D0_fused'][i]),1e-20))
 samples.append(row)
 if fix[i] or ei_harm[i] or focus[i]:sample_details.append(row)
assert fix.sum()==7 and harm.sum()==0 and ei_harm.sum()==7 and ((pred['EI']!=y)&(pred['D2']==y)).sum()==5
assert ((y==1)&(pred['D0']==3)).sum()==8 and ((y==2)&(pred['D0']==3)).sum()==10
# Raw split files and only the train/val metadata are patient-audit inputs.
meta=pt(ROOT/'reproduction/demo_paired_screen_20261022/verified_download/cache/metadata.pt');mapping=js(ROOT/'datasplit/mapping_mmc-amd.json')
data={};pair_rows=[];proxies={}
for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
 file=ROOT/'datasplit'/folder/'anno.txt';sha(file);lines=[l.split('\t') for l in file.read_text().splitlines()];unique={l[0]:l[1] for l in lines};assert set(unique)==set(meta[split]['ids'])
 assert all(mapping[unique[i]]==int(v) for i,v in zip(meta[split]['ids'],meta[split]['labels']))
 counter=Counter(c for _,c in lines);uc=Counter(unique.values());proxies[split]=defaultdict(list)
 for id_,label in unique.items():
  parts=[Path(x).stem for x in id_.split(',')];eyes=[re.search(r'-(l|r)$',x,re.I) for x in parts];eye=[x.group(1).lower() if x else 'unknown' for x in eyes]
  stripped=[re.sub(r'^[fo]-[a-z]-','',x,flags=re.I) for x in parts];proxy=re.sub(r'-(l|r)$','',stripped[0],flags=re.I)
  proxies[split][proxy].append(id_)
  pair_rows.append({'split':split,'ID':id_,'class':label,'CFP_filename_eye_token':eye[0],'OCT_filename_eye_token':eye[1],'paired_body_strings_equal':stripped[0]==stripped[1],'filename_subject_proxy_NOT_verified_patient_ID':proxy,'verified_patient_ID':'missing','exam_date':'missing','patient_identity_confirmed':False})
 data[split]={'rows':len(lines),'unique_records':len(unique),'class_rows':dict(counter),'class_unique':dict(uc),'sampling_multipliers':{c:counter[c]/uc[c] for c in mapping},'extra_repeat_fraction':1-len(unique)/len(lines)}
train=set(meta['train']['ids']);val=set(meta['val']['ids']);assert not train&val
assert not any({x.split(',')[j] for x in train}&{x.split(',')[j] for x in val} for j in [0,1])
overlap=set(proxies['train'])&set(proxies['val'])
patient={'data':data,'exact_pair_overlap':0,'single_modality_overlap':[0,0],'filename_proxy_overlap_count':len(overlap),'verified_patient_metadata_available':False,'patient_independence':'无法核实','repeat_exam_independence':'无法核实','side_tokens':{s:dict(Counter(r['CFP_filename_eye_token'] for r in pair_rows if r['split']==s)) for s in ['train','val']},'within_split_multi_record_proxies':{s:sum(len(v)>1 for v in proxies[s].values()) for s in proxies},'proxy_is_not_patient_identity':True,'dates_missing_all_records':True}
sha(ROOT/'README.md');sha(ROOT/'data/dataset.py')
cross=[]
for j,g in enumerate(['CFP','OCT','Joint']):
 q=prob['D2'][np.arange(79),y]-prob['D0'][np.arange(79),y]
 cross.append({'group':g,'Pearson_delta_gate_delta_true_probability_all79':float(np.corrcoef(delta[:,j],q)[0,1]),'interpretation':'Descriptive, pooled classes and correlated gates; not causal or independent evidence.'})
summary={'state':'analyzed','time':datetime.now().astimezone().isoformat(),'metrics':metrics,'changed_parameter_norms':changed,'gate_statistics':stats,'gate_probability_associations':cross,'corrected':int(fix.sum()),'harmed_DeMo':int(harm.sum()),'harmed_EI':int(ei_harm.sum()),'both_wrong':int(((pred['D0']!=y)&(pred['D2']!=y)).sum()),'fused_relative_change':describe(np.array([x['relative_fused_change'] for x in samples])),'patient_audit':patient,'capture_reconstruction':receipt['replay'],'unique_cause_identified':False}
save('analysis.json',summary);save('patient_audit.json',patient);save('local_inputs_read.json',READS)
csvsave('all79_gate_scores_changes.csv',samples);csvsave('group_class_logit_contributions.csv',contribution_rows);csvsave('gate_distributions.csv',gate_rows);csvsave('critical_samples.csv',sample_details);csvsave('train_val_identity_inventory.csv',pair_rows)
print(json.dumps({'metrics':{n:{k:m[k] for k in ['mAP','mAUC','mS2','accuracy']} for n,m in metrics.items()},'gates':{k:stats[k] for k in ['all','D2_fixes','known18']},'patient':patient,'relative_change':summary['fused_relative_change']},ensure_ascii=False,indent=2))
