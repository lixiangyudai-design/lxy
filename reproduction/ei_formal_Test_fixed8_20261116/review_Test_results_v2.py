"""Independent saved-array metric review; no model inference or fitting."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support,confusion_matrix
H=Path(__file__).resolve().parent;R=H/'results';O=H/'independent_review_verified';O.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=R/'all8_predictions_with_labels.npz'
with np.load(source,allow_pickle=False) as a:z={k:a[k].copy() for k in a.files}
with (R/'complete_metrics.csv').open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
with (R/'per_class_metrics.csv').open(encoding='utf-8-sig',newline='') as f:classes=list(csv.DictReader(f))
y=z['labels'];assert len(set(z['record_ids']))==len(y)
results=[];maxdiff=0.
for arm in sorted(t['arm'] for t in old):
    x=z[arm+'_logits'].astype(np.float64);p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    assert np.array_equal(p,z[arm+'_probabilities']);pred=x.argmax(1)
    pp,rr,ff,s=precision_recall_fscore_support(y,pred,labels=range(4),zero_division=0);cm=confusion_matrix(y,pred,labels=range(4))
    tn=len(y)-cm.sum(0)-cm.sum(1)+cm.diagonal();sp=tn/(len(y)-cm.sum(1));s2=np.divide(2*rr*sp,rr+sp,out=np.zeros(4),where=rr+sp>0)
    ap=[average_precision_score(y==c,p[:,c]) for c in range(4)];auc=[roc_auc_score(y==c,p[:,c]) for c in range(4)]
    m=dict(correct=int((pred==y).sum()),mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),Precision=float(pp.mean()),Recall=float(rr.mean()),F1=float(ff.mean()),accuracy=float((pred==y).mean()),mS2=float(s2.mean()))
    row=next(t for t in old if t['arm']==arm)
    for k,v in m.items():diff=abs(v-float(row[k]));maxdiff=max(maxdiff,diff);assert diff==0,(arm,k,diff)
    for c in range(4):
        cl=next(t for t in classes if t['arm']==arm and t['class_name']==['no_amd','dry_amd','pcv','wet_amd'][c])
        assert json.loads(cl['confusion_matrix_row'])==cm[c].tolist()
        for k,v in [('AP',ap[c]),('AUC',auc[c]),('Precision',pp[c]),('Recall',rr[c]),('F1',ff[c])]:assert float(cl[k])==v
    results.append(dict(arm=arm,**m))
lock=json.loads((H/'execution_source_lock_BEFORE_Test.json').read_text())
self_name='execution_source_lock_BEFORE_Test.json'
assert lock['files'][self_name]==hashlib.sha256(b'').hexdigest()
assert all(sha(H/p)==h for p,h in lock['files'].items() if p!=self_name)
receipts=H.parent/'ei_independent_holdout_eligibility_20261116/ssh_metadata_session/ssh_receipts.jsonl'
rr=[json.loads(l) for l in receipts.read_text().splitlines()]
upload=next(q for q in rr if q.get('op')=='put' and q.get('remote','').endswith('/execution_source_lock_BEFORE_Test.json'))
assert upload['sha256']==sha(H/self_name)
protocol=json.loads((H/'protocol.json').read_text())
ann=H.parent.parent/'datasplit/mmc-amd_test/anno.txt'
assert sha(ann)==protocol['expected_annotation_SHA256']['test']
rs=[l.rsplit('\\t',1) if '\t' not in l else l.rsplit('\t',1) for l in ann.read_text().splitlines() if l.strip()]
assert [r[0] for r in rs]==z['record_ids'].tolist()
mapping=dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
assert [mapping[r[1]] for r in rs]==y.tolist()
with (O/'metrics_recomputed.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
receipt=dict(state='PASS_INDEPENDENT_SAVED_ARRAY_REVIEW',records=len(y),all8=True,all_metrics_exact=True,max_metric_difference=maxdiff,
    source_SHA256=sha(source),pre_Test_locked_inputs_unchanged=True,new_model_forward=0,parameter_updates=0)
with (O/'review_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt,indent=2))
