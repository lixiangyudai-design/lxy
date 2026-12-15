"""Independent local NumPy metrics and download-integrity verification."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,hashlib
import numpy as np
OUT=Path(__file__).resolve().parent
DEST=OUT/'verified_download'
receipt=json.loads((OUT/'delivery_receipt.json').read_text())
archive=OUT/'verified_trial_delivery.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
assert not DEST.exists()
with ZipFile(archive) as z:
    manifest=json.loads(z.read('download_manifest.json'))
    for row in manifest:
        data=z.read(row['name']);assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']
        target=(DEST/row['name']).resolve();assert target.is_relative_to(DEST.resolve())
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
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
    return dict(class_AP=ap,class_AUC=auc,class_precision=pre.tolist(),class_F1=f1.tolist(),class_support=cm.sum(1).tolist(),mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),mS2=float(s2.mean()),Precision=float(pre.mean()),Recall=float(rec.mean()),F1=float(f1.mean()),accuracy=float(np.mean(pred==y)),confusion_matrix=cm.tolist(),recall=rec.tolist())

summary=json.loads((DEST/'verification/summary.json').read_text())
metricrows=list(csv.DictReader((DEST/'verification/comparison_metrics.csv').open(encoding='utf-8-sig')))
classrows=list(csv.DictReader((DEST/'verification/per_class_metrics.csv').open(encoding='utf-8-sig')))
allpoints={};traces=[];counter=0
for arm in ['A_MSRA','B_SELF','C_INT','C_CONTEXT_ROLL']:
    folder=DEST/('C_INT' if arm=='C_CONTEXT_ROLL' else arm)
    steps=[147] if arm=='C_CONTEXT_ROLL' else [0,147]
    for step in steps:
        name='context_roll147' if arm=='C_CONTEXT_ROLL' else 'validation_step%04d'%step
        d=dict(np.load(folder/(name+'.npz'),allow_pickle=False));logged=json.loads((folder/(name+'.json')).read_text())
        for kind in ['single','mean']:
            m=metric(d[kind],d['labels'],True);counter+=1
            row=next(r for r in metricrows if r['arm']==arm and int(r['step'])==step and r['input']==kind)
            for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
                assert abs(m[k]-logged['metrics'][kind][k])<1e-10,(arm,step,kind,k)
                assert abs(m[k]*100-float(row[k]))<1e-10
            assert int(row['correct'])==int((d[kind].argmax(1)==d['labels']).sum())
            assert m['confusion_matrix']==logged['metrics'][kind]['confusion_matrix']
            for c,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
                r=next(r for r in classrows if r['arm']==arm and int(r['step'])==step and r['input']==kind and r['class_name']==cn)
                for col,key in [('AP','class_AP'),('AUC','class_AUC'),('Precision','class_precision'),('Recall','recall'),('F1','class_F1')]:assert abs(float(r[col])-100*m[key][c])<1e-10
                assert json.loads(r['confusion_row'])==m['confusion_matrix'][c]
        allpoints[(arm,step)]=d
    if arm!='C_CONTEXT_ROLL':
        trace=json.loads((folder/'training_batch_trace.json').read_text());assert len(trace)==147;traces.append(trace)
        done=json.loads((folder/'completed.json').read_text())
        assert done['iterations']==147 and hashlib.sha256((folder/'endpoint147_adapter.pt').read_bytes()).hexdigest()==done['checkpoint_sha256']
        assert json.loads((DEST/(arm+'_exit.json')).read_text())['exit_code']==0
assert traces[0]==traces[1]==traces[2]
assert counter==14
for arm in ['B_SELF','C_INT']:
    assert all(np.array_equal(allpoints[(arm,0)][k],allpoints[('A_MSRA',0)][k]) for k in ['ids','labels','single','mean','counts'])
    assert np.array_equal(allpoints[(arm,147)]['mean'].argmax(1),allpoints[('A_MSRA',147)]['mean'].argmax(1))
for g in summary['gate_statistics']:
    weights=np.array([r['weights'] for r in json.loads((DEST/g['arm']/('validation_gates_step%04d.json'%g['step'])).read_text())])
    assert len(weights)==g['rows'] and abs(float(np.abs(weights-.25).max())-g['max_deviation_from_uniform'])<1e-12
status=dict(state='COMPLETED_AND_LOCALLY_RECOMPUTED',files_verified=len(manifest),archive_sha256=receipt['archive_sha256'],overall_metric_rows_recomputed=counter,per_class_rows_recomputed=len(classrows),paired_training_batches_verified=147,all_endpoint_predictions_identical=True,checkpoint_small_file_hashes_verified=True,checkpoint_tensor_validation='CPU server verifier only; no local torch rerun',no_test=True,total_updates=441)
with (OUT/'local_completion_audit.json').open('x',encoding='utf-8') as f:json.dump(status,f,ensure_ascii=False,indent=2)
print(json.dumps(status))
print((DEST/'verification/comparison_metrics.csv').read_text(encoding='utf-8-sig'))
