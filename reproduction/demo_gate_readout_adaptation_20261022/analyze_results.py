"""Independent probability-metric and paired-sample audit of the factorial run."""
import json,csv,sys,hashlib,tarfile,math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];D=P/'verified_download'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from adaptation import ALLOWED
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.shared_gate_control_20261019 import tensor_hash
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
 with (P/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def csvsave(name,rows):
 with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert sha(P/'results.tar.gz')==sys.argv[1];D.mkdir(exist_ok=True)
with tarfile.open(P/'results.tar.gz') as t:
 for m in t.getmembers():
  path=(D/m.name).resolve();assert m.isfile() and path.is_relative_to(D.resolve());path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('xb') as f:f.write(t.extractfile(m).read())
manifest=read(D/'export_manifest.json');assert all(sha(D/f)==h for f,h in manifest.items())
assert (D/'run.exit').read_text()=='0' and read(D/'server_post_status.json')['actual_python_exited']
done=read(D/'run/completed.json');assert done['state']=='completed'
old=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
ck=torch.load(old/'run/demo/best_head.pt',map_location='cpu',weights_only=True)['state_dict']
base=np.load(old/'prepare/baseline_validation.npz');original=np.load(old/'run/demo/validation_step0441.npz');y=original['labels'];op=original['scores'].argmax(1);bp=base['scores'].argmax(1)
assert np.array_equal(original['ids'],base['ids']) and np.array_equal(y,base['labels'])
metrics=[];cases=[];classes=[];matrices={};summary={};history={};allmetrics={}
for arm in ['D0','D1','D2','D3']:
 steps=[0] if arm=='D0' else list(range(0,1471,147));rows=[];allmetrics[arm]={}
 for step in steps:
  a=np.load(D/f'run/{arm}/validation_step{step:04d}.npz');r=read(D/f'run/{arm}/validation_step{step:04d}.json')
  for k in ['ids','labels']:assert np.array_equal(a[k],original[k])
  if step==0:assert np.array_equal(a['scores'],original['scores'])
  m=evaluate(a['scores'],y)['metrics']['softmax'];pred=a['scores'].argmax(1);z=a['scores'].astype(float);prob=np.exp(z-z.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
  for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(m[key]-r['metrics'][key])<1e-14
  passed=round(m['accuracy']*79)>=69 and m['mS2']>=.8926492241223802 and m['recall'][1]>=.8 and m['recall'][2]>=.8 and m['recall'][0]>=1 and m['recall'][3]>=14/19
  assert passed==r['eligible'];assert m['confusion_matrix']==r['metrics']['confusion_matrix']
  ce=float(torch.nn.functional.cross_entropy(torch.from_numpy(a['scores']),torch.from_numpy(y)));assert abs(ce-r['validation_CE'])<1e-6
  facts={'correct':int((pred==y).sum()),'fix_DeMo':int(((op!=y)&(pred==y)).sum()),'harm_DeMo':int(((op==y)&(pred!=y)).sum()),'fix_EI':int(((bp!=y)&(pred==y)).sum()),'harm_EI':int(((bp==y)&(pred!=y)).sum()),'dry_to_wet':int(((y==1)&(pred==3)).sum()),'PCV_to_wet':int(((y==2)&(pred==3)).sum())}
  row={'arm':arm,'iteration':step,**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},'val_CE':ce,'train_CE_interval':r['train_CE_last_interval'],'eligible':passed,**facts};rows.append(row);metrics.append(row);allmetrics[arm][str(step)]=m;matrices[arm+'_'+str(step)]=m['confusion_matrix']
  for c,name in enumerate(CLASS_NAMES):classes.append({'arm':arm,'iteration':step,'class':name,'Precision':m['class_precision'][c],'Recall':m['recall'][c],'F1':m['class_F1'][c],'AP':m['class_AP'][c],'AUC':m['class_AUC'][c]})
  for i,id_ in enumerate(a['ids']):cases.append({'arm':arm,'iteration':step,'ID':str(id_),'true':CLASS_NAMES[int(y[i])],'pred':CLASS_NAMES[int(pred[i])],'DeMo_pred':CLASS_NAMES[int(op[i])],'EI_pred':CLASS_NAMES[int(bp[i])],**{'prob_'+c:float(prob[i,j]) for j,c in enumerate(CLASS_NAMES)},'fix_DeMo':bool(op[i]!=y[i] and pred[i]==y[i]),'harm_DeMo':bool(op[i]==y[i] and pred[i]!=y[i]),'fix_EI':bool(bp[i]!=y[i] and pred[i]==y[i]),'harm_EI':bool(bp[i]==y[i] and pred[i]!=y[i])})
 best=max(rows,key=lambda x:x['mAP']);passing=[x for x in rows if x['eligible']];candidate=max(passing,key=lambda x:x['mAP']) if passing else None
 assert best['iteration']==done['arms'][arm]['best_mAP']['iteration'];assert (candidate is None)==(done['arms'][arm]['candidate'] is None)
 if candidate:assert candidate['iteration']==done['arms'][arm]['candidate']['iteration']
 summary[arm]={'best_mAP':best,'candidate':candidate,'final':rows[-1],'passing_steps':[x['iteration'] for x in passing]}
 for name,h in done['arms'][arm]['checkpoints'].items():
  f=D/'run'/arm/name;assert sha(f)==h;payload=torch.load(f,map_location='cpu',weights_only=True);s=payload['state_dict']
  assert s.keys()==ck.keys() and all(torch.equal(t,ck[n]) for n,t in s.items() if n not in ALLOWED[arm])
  assert all(torch.isfinite(t).all() for t in s.values() if t.is_floating_point())
  if name=='best_mAP.pt':assert tensor_hash(s.items())==done['arms'][arm]['best_mAP']['state_sha256']
 if arm!='D0':
  logs=[json.loads(x) for x in (D/f'run/{arm}/training.jsonl').read_text().splitlines()];assert len(logs)==1470 and [x['iteration'] for x in logs]==list(range(1,1471));history[arm]=logs
  assert all(math.isfinite(x['CE']) for x in logs)
assert all([(x['indices'],x['labels'],x['lr']) for x in history[a]]==[(x['indices'],x['labels'],x['lr']) for x in history['D1']] for a in ['D2','D3'])
meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True);rng=torch.Generator().manual_seed(0);balanced=meta['balanced_index'];perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
for step,row in enumerate(history['D1'],1):
 if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
 ix=perm[cursor:cursor+8];cursor+=8;assert row['indices']==ix.tolist() and row['labels']==meta['train']['labels'][ix].tolist()
 lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/1323));assert abs(lr-row['lr'])<1e-17
contrasts=[]
for step in range(0,1471,147):
 for left,right in [('D1','D0'),('D2','D0'),('D3','D1'),('D3','D2')]:
  l=allmetrics[left][str(step)];rr=allmetrics[right]['0' if right=='D0' else str(step)]
  contrasts.append({'iteration':step,'contrast':left+'-'+right,**{k:(l[k]-rr[k])*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}})
save('independent_verification.json',{'state':'passed','time':datetime.now().astimezone().isoformat(),'summary':summary,'all_metrics':allmetrics,'all_34_validation_points_recomputed':len(metrics)==34,'all_checkpoints_frozen_tensors_equal':True,'three_train_streams_identical':True,'no_Test':True,'controls':{'EI_MSRA':evaluate(base['scores'],y)['metrics']['softmax']},'checkpoints':{a:d['checkpoints'] for a,d in done['arms'].items()}})
csvsave('all_validation_metrics.csv',metrics);csvsave('per_class_metrics.csv',classes);csvsave('per_sample_changes.csv',cases);csvsave('matched_step_contrasts.csv',contrasts);save('confusion_matrices.json',matrices)
print(json.dumps(summary,indent=2))
