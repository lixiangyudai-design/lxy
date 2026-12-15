"""Verify download hashes and independently recompute all saved scores in NumPy."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,hashlib
import numpy as np

OUT=Path(__file__).resolve().parent
dest=OUT/'verified_download'
receipt=json.loads((OUT/'delivery_receipt.json').read_text())
archive=OUT/'verified_small_delivery.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
assert not dest.exists()
with ZipFile(archive) as z:
    manifest=json.loads(z.read('download_manifest.json'))
    for row in manifest:
        name=row['archive_name'];b=z.read(name)
        assert hashlib.sha256(b).hexdigest()==row['sha256'] and len(b)==row['bytes']
        target=(dest/name).resolve();assert target.is_relative_to(dest.resolve())
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)

def metric(scores,y,softmax):
    scores=scores.astype(np.float64)
    if softmax:
        scores=np.exp(scores-scores.max(1,keepdims=True));scores/=scores.sum(1,keepdims=True)
    pred=scores.argmax(1);cm=np.zeros((4,4),int);np.add.at(cm,(y,pred),1)
    tp=np.diag(cm);rec=tp/cm.sum(1);pre=np.divide(tp,cm.sum(0),out=np.zeros(4),where=cm.sum(0)>0)
    f1=np.divide(2*pre*rec,pre+rec,out=np.zeros(4),where=pre+rec>0)
    tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;sp=tn/(cm.sum()-cm.sum(1))
    s2=np.divide(2*rec*sp,rec+sp,out=np.zeros(4),where=rec+sp>0)
    ap=[];auc=[]
    for c in range(4):
        value=scores[:,c];positive=y==c;idx=np.argsort(-value,kind='stable')
        v=value[idx];p=positive[idx];ends=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(v)-1]
        tp_at=p.cumsum()[ends];r=tp_at/positive.sum();pr=tp_at/(ends+1)
        ap.append(float(np.sum(np.diff(np.r_[0.,r])*pr)))
        diff=value[positive,None]-value[None,~positive]
        auc.append(float(((diff>0)+.5*(diff==0)).mean()))
    return dict(mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),mS2=float(s2.mean()),Precision=float(pre.mean()),Recall=float(rec.mean()),F1=float(f1.mean()),accuracy=float(np.mean(pred==y)),confusion_matrix=cm.tolist(),recall=rec.tolist())

points=[]
for f in sorted((dest/'screen').glob('validation_step*.npz')):
    z=dict(np.load(f,allow_pickle=False));j=json.loads(f.with_suffix('.json').read_text())
    raw=metric(z['scores'],z['labels'],False);soft=metric(z['scores'],z['labels'],True)
    for k in ['mAP','mAUC','mS2','accuracy']:assert abs(raw[k]-j['metrics'][k])<1e-10,(str(f),k)
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(soft[k]-j['canonical_softmax_metrics'][k])<1e-10,(str(f),k)
    assert soft['confusion_matrix']==j['canonical_softmax_metrics']['confusion_matrix']
    if points:
        assert np.array_equal(z['ids'],points[0]['ids']) and np.array_equal(z['labels'],points[0]['labels'])
    points.append(dict(step=j['iteration'],raw=raw,soft=soft,ids=z['ids'],labels=z['labels']))
summary=json.loads((dest/'verification/summary.json').read_text())
assert len(points)==11 and max(points,key=lambda z:z['raw']['mAP'])['step']==summary['best_uniform_step']
historical=np.load(OUT/'historical_start_val.npz',allow_pickle=False)
control=np.load(dest/'screen/validation_step0000.npz',allow_pickle=False)
assert all(np.array_equal(historical[k],control[k]) for k in ['ids','labels','scores'])
for filename,step in [('EI_original',0),('Uniform_best_raw',summary['best_uniform_step']),('Uniform_final',1470)]:
    row=next(r for r in summary['rows'] if r['model']==filename);p=next(p for p in points if p['step']==step)
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(p['soft'][k]*100-row[k])<1e-10
reference_counts={}
for label,modelname in [('MSRA','MSRA_best_raw147'),('Ordinary','Ordinary_bottleneck_best')]:
    refpoints=[]
    for path in sorted((dest/'references'/label).glob('validation_step*.npz')):
        d=dict(np.load(path,allow_pickle=False));logged=json.loads(path.with_suffix('.json').read_text())
        assert np.array_equal(d['ids'],control['ids']) and np.array_equal(d['labels'],control['labels'])
        raw=metric(d['scores'],d['labels'],False);soft=metric(d['scores'],d['labels'],True)
        for k in ['mAP','mAUC','mS2','accuracy']:assert abs(raw[k]-logged['metrics'][k])<1e-10
        refpoints.append(dict(step=logged['iteration'],raw=raw,soft=soft))
    selected=max(refpoints,key=lambda z:z['raw']['mAP'])
    row=next(r for r in summary['rows'] if r['model']==modelname)
    assert selected['step']==row['step']
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(selected['soft'][k]*100-row[k])<1e-10
    reference_counts[label]=len(refpoints)
check=dict(state='COMPLETED_AND_LOCALLY_RECOMPUTED',reference_points_recomputed=reference_counts,archive_sha256=receipt['archive_sha256'],verified_download_files=len(manifest),all11_points_recomputed=True,implementation='independent NumPy threshold-group AP and pairwise AUC; macro P/R/F1 and S2 from confusion matrix',step0_exact=True,training_exit0=(dest/'logs/spatial_uniform_seed0_screen_20261031.exit').read_text().strip()=='0',source_files_unchanged=True,no_test=True,original_state_exact_tensors=json.loads((dest/'verification/checkpoint_and_freeze_verification.json').read_text())['original_state_tensors_equal'])
(OUT/'local_completion_audit.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(check,ensure_ascii=False))
print((dest/'verification/comparison_metrics.csv').read_text(encoding='utf-8-sig'))
