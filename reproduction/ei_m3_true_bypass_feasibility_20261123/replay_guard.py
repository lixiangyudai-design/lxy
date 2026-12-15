from pathlib import Path
import json,csv,hashlib,sys
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parent
P=R/'ei_mmc_legacy_three_modules_pooled_audit_20261123';T=R/'ei_formal_Test_fixed8_20261116'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def out(n,data):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for prefix,n in [(P,'results_SHA256SUMS.txt'),(T/'results','SHA256SUMS.txt')]:
 for l in (prefix/n).read_text(encoding='utf-8-sig').splitlines():
  h,k=l.split('  ',1);assert sha(prefix/k)==h,k
for n,h in read(P/'server_delivery.json').items():assert sha(P/n)==h,n
for n,h in read(T/'local_asset_manifest.json').items():
 n=n.replace(chr(92),'/')
 if n.startswith('bundles/') or n.endswith('.py'):assert sha(T/n)==h,n
sys.path.insert(0,str(T))
from frozen_readout import load_npz,infer
from single_label_metrics import evaluate, CLASS_NAMES as C
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.set_grad_enabled(False)
old=load_npz(T/'results/all8_predictions_with_labels.npz')
test=load_npz(T/'results/M111_action_endpoints.npz')
assert np.array_equal(old['record_ids'],test['record_ids'])
on,off=(load_npz(P/f'frozen_upstream/MSRA_{k}.npz') for k in ('ON','OFF'))
dev,d=infer(on,off)
ind=read(P/'protocol.json')['selected_indices']
assert len(ind)==40 and len(old['labels'])==79
def pack(I,Y,base,prev,od,ix):
 z,r=od['candidate_logits'][ix],od['adopt'][ix].astype(bool)
 a=od['anchor_logits'][ix]
 b=base[ix];o=prev[ix]
 assert np.array_equal(np.where(r[:,None],z,a),o)
 q=np.where(r[:,None],z,b)
 assert np.array_equal(q[~r],b[~r])
 assert np.array_equal(q[r],z[r])
 return (I[ix],Y[ix],dict(base=b,old=o,bypass=q,raw=z,anchor=a),r)
A=pack(old['record_ids'],old['labels'],old['M110_logits'],old['M111_logits'],test,np.arange(79))
B=pack(on['ids'],on['labels'],dev['M110'],dev['M111'],d['M111'],ind)
allrec=np.r_[A[0],B[0]]; assert len(set(allrec))==119
CMB=(allrec,np.r_[A[1],B[1]],{k:np.concatenate([A[2][k],B[2][k]]) for k in A[2]},np.r_[A[3],B[3]])
ref={(x['split'],x['arm']):x for x in rows(P/'all_metrics.csv')}
ms=[]; cs=[]; details=[]
for s,(I,Y,Z,r) in [('test79',A),('dev40',B),('pooled119',CMB)]:
 base=Z['base'].argmax(1); raw=Z['raw'].argmax(1); oldp=Z['old'].argmax(1); changed=raw!=base
 repair=(base!=Y)&(raw==Y); harm=(base==Y)&(raw!=Y)
 for k,a in Z.items():
  p=a.argmax(1); v=evaluate(a,Y)['metrics']['softmax']
  row=dict(split=s,condition=k,N=len(Y),correct=int((p==Y).sum()),
   MacroF1=v['F1'],mAP=v['mAP'],mAUC=v['mAUC'],mS2=v['mS2'],
   dry_recall=v['recall'][1],PCV_recall=v['recall'][2],wet_recall=v['recall'][3],
   corrected=int(((p==Y)&(base!=Y)).sum()),new_errors=int(((p!=Y)&(base==Y)).sum()))
  if k in ('base','old'):
   rr=ref[(s,'M110' if k=='base' else 'M111')]
   assert int(rr['correct'])==row['correct'] and abs(float(rr['mAP'])-row['mAP'])<1e-14
  ms.append(row)
  print(s,k,row['correct'],row['corrected'],row['new_errors'],*(f"{100*row[q]:.2f}" for q in ('MacroF1','mAP','dry_recall','PCV_recall','wet_recall')))
 oracle=dict(split=s,N=len(Y),candidate_class_changes=int(changed.sum()),candidate_repairs=int(repair.sum()),candidate_harms=int(harm.sum()),
  old_selector_candidate_repairs_accepted=int((repair&r).sum()),old_selector_candidate_harms_accepted=int((harm&r).sum()),
  oracle_correct_count=int((base==Y).sum()+repair.sum()),oracle_dry_PCv_wet_additional_correct=[int((repair&(Y==j)).sum()) for j in (1,2,3)])
 cs.append(oracle);print('opportunity',oracle)
 if s!='pooled119':
  for i,rid in enumerate(I):
   if not changed[i] and base[i]==oldp[i]:continue
   details.append(dict(split=s,record_id=rid,truth=C[Y[i]],**{k:C[Z[k][i].argmax()] for k in Z},
     old_accept=bool(r[i]),raw_candidate_repairs=bool(repair[i]),raw_candidate_harms=bool(harm[i])))
out('frozen_bypass_metrics.csv',ms);out('candidate_opportunity.csv',cs);out('changed_cases.csv',details)