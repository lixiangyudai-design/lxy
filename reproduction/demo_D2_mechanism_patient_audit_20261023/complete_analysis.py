import json,csv,hashlib,math,re
from pathlib import Path
from datetime import datetime
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'reproduction/demo_gate_readout_adaptation_20261022';D=OLD/'verified_download'
reads={}
def sha(p):reads[str(p)]=hashlib.sha256(Path(p).read_bytes()).hexdigest();return reads[str(p)]
def js(p):sha(p);return json.loads(Path(p).read_text(encoding='utf8'))
def csvread(p):sha(p);return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def save(n,x):
 with (P/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def csvsave(n,rs):
 with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
sha(P/'captured.npz');a=np.load(P/'captured.npz');rs=csvread(P/'all79_gate_scores_changes.csv');y=a['labels'];p0=a['D0_scores'].argmax(1);p2=a['D2_scores'].argmax(1)
assert len(rs)==79 and [r['ID'] for r in rs]==a['ids'].tolist()
for i,r in enumerate(rs):
 for n in ['D0','D2','EI']:
  z=a[n+'_scores'][i].astype(float);prob=np.exp(z-z.max());prob/=prob.sum()
  assert r[n+'_pred']==['no_amd','dry_amd','pcv','wet_amd'][int(z.argmax())]
  for j,c in enumerate(['no_amd','dry_amd','pcv','wet_amd']):assert abs(float(r[n+'_prob_'+c])-prob[j])<1e-14
 for j,g in enumerate(['CFP','OCT','Joint']):
  assert float(r['D0_gate_'+g])==a['D0_gates'][i,j] and float(r['D2_gate_'+g])==a['D2_gates'][i,j]
  assert abs(float(r['delta_gate_'+g])-(float(a['D2_gates'][i,j])-float(a['D0_gates'][i,j])))<1e-14
dec=[];fix=(p0!=y)&(p2==y);votes=[]
for i,id_ in enumerate(a['ids']):
 wrong=int(p0[i])
 if wrong==y[i]:
  z=a['D0_scores'][i].copy();z[int(y[i])]=-np.inf;wrong=int(z.argmax())
 v=(a['D2_contributions'][i,:,int(y[i])]-a['D2_contributions'][i,:,wrong])-(a['D0_contributions'][i,:,int(y[i])]-a['D0_contributions'][i,:,wrong])
 if fix[i]:votes.append(v)
 for j,g in enumerate(['CFP','OCT','Joint']):dec.append({'ID':str(id_),'true':int(y[i]),'fixed_original_competitor':wrong,'group':g,'delta_true_minus_original_competitor_contribution':float(v[j]),'D2_corrected':bool(fix[i])})
csvsave('decision_margin_decomposition.csv',dec)
context={}
for arm in ['D1','D2','D3']:
 f=D/f'run/{arm}/training.jsonl';sha(f);logs=[json.loads(x) for x in f.read_text().splitlines()];assert len(logs)==1470
 vals=[]
 for step in range(0,1471,147):
  r=js(D/f'run/{arm}/validation_step{step:04d}.json');vals.append({'step':step,'mAP':r['metrics']['mAP'],'accuracy':r['metrics']['accuracy'],'mS2':r['metrics']['mS2'],'val_CE':r['validation_CE'],'train_CE_interval':r['train_CE_last_interval']})
 context[arm]={'first147_train_CE':float(np.mean([x['CE'] for x in logs[:147]])),'last147_train_CE':float(np.mean([x['CE'] for x in logs[-147:]])),'validations':vals}
csvs=csvread(OLD/'per_sample_changes.csv');classes=csvread(OLD/'per_class_metrics.csv');contrasts=csvread(OLD/'matched_step_contrasts.csv');sha(OLD/'融合门控与分类读出适配_受控实验审计报告.md')
target=set(a['ids'][fix]);persistence=[]
for step in range(0,1471,147):
 rows=[x for x in csvs if x['arm']=='D2' and int(x['iteration'])==step];assert len(rows)==79
 persistence.append({'step':step,'735_corrected_cases_still_correct':sum(x['true']==x['pred'] for x in rows if x['ID'] in target)})
docs={}
for filename in ['README.md','REPRODUCTION.md']:
 f=ROOT/filename
 if f.exists():
  sha(f);lines=f.read_text(encoding='utf8').splitlines();docs[filename]=[{'line':i+1,'text':s} for i,s in enumerate(lines) if re.search('patient|subject|eye.?side|visit|exam.?date|患者|眼别|检查日期',s,re.I)]
votes=np.array(votes);delta=(a['D2_gates']-a['D0_gates'])[fix]
save('extended_analysis.json',{'state':'verified','time':datetime.now().astimezone().isoformat(),'all79_CSV_probabilities_and_gates_verified':True,'actual_competitor_votes_7corrected_mean':votes.mean(0).tolist(),'dominant_positive_delta_group_counts_7corrected':np.bincount(votes.argmax(1),minlength=3).tolist(),'gate_increase_counts_7corrected':(delta>0).sum(0).tolist(),'gate_decrease_counts_7corrected':(delta<0).sum(0).tolist(),'D2_corrected_case_persistence':persistence,'training_context':context,'patient_metadata_mentions_in_local_docs':docs,'read_manifest':reads})
save('execution_commands.json',{'remote_capture':'EI_USE_SDPA=1 /root/autodl-tmp/ei_reproduction_20261017/venv/bin/python /root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_D2_mechanism_patient_audit_20261023/capture.py','local_analysis':'D:/python/python.exe -X utf8 reproduction/demo_D2_mechanism_patient_audit_20261023/analyze.py','local_independent_check':'D:/python/python.exe -X utf8 reproduction/demo_D2_mechanism_patient_audit_20261023/complete_analysis.py','no_backward_or_parameter_update':True,'no_Test':True})
print(json.dumps({'votes':votes.mean(0).tolist(),'leaders':np.bincount(votes.argmax(1),minlength=3).tolist(),'increases':(delta>0).sum(0).tolist(),'losses':{a:[v['first147_train_CE'],v['last147_train_CE']] for a,v in context.items()},'persistence':persistence,'docs':docs},ensure_ascii=False,indent=2))
