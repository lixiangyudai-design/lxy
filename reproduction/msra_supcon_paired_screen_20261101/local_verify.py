"""Independent NumPy metric arithmetic and artifact checks; no model inference."""
from pathlib import Path
import ast,csv,hashlib,json,zipfile
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];DEST=OUT/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
receipt=read(OUT/'delivery_receipt.json');archive=OUT/'verified_delivery.zip'
assert sha(archive)==receipt['archive_sha256'];DEST.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('download_manifest.json'))
    for entry in manifest:
        b=z.read(entry['name']);assert len(b)==entry['bytes'] and hashlib.sha256(b).hexdigest()==entry['sha256']
        target=(DEST/entry['name']).resolve();assert target.is_relative_to(DEST.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(b)
# Reuse only the previously audited standalone NumPy arithmetic function.
old=ROOT/'reproduction/msra_scale_condition_control_20261031/local_verify.py'
tree=ast.parse(old.read_text(encoding='utf-8'));function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metric')
namespace={'np':np};exec(compile(ast.Module(body=[function],type_ignores=[]),str(old),'exec'),namespace)
metric=namespace['metric']
overall=list(csv.DictReader((DEST/'verification/comparison_metrics.csv').open(encoding='utf-8-sig')))
classes=list(csv.DictReader((DEST/'verification/per_class_metrics.csv').open(encoding='utf-8-sig')))
summary=read(DEST/'verification/summary.json');data={};traces=[];counter=0
for arm in ['CE_ONLY','CE_SUPCON']:
    folder=DEST/arm;done=read(folder/'completed.json')
    assert done['iterations']==147 and sha(folder/'endpoint147_adapter.pt')==done['checkpoint_sha256']
    assert read(DEST/(arm+'_exit.json'))['exit_code']==0
    trace=read(folder/'training_batch_trace.json');assert len(trace)==147;traces.append(trace)
    for step in [0,147]:
        z=dict(np.load(folder/('validation_step%04d.npz'%step),allow_pickle=False));data[arm,step]=z
        logged=read(folder/('validation_step%04d.json'%step))
        for kind in ['single','mean']:
            m=metric(z[kind],z['labels'],True);counter+=1
            row=next(r for r in overall if r['arm']==arm and int(r['step'])==step and r['input']==kind)
            for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
                assert abs(m[k]-logged['metrics'][kind][k])<1e-10
                assert abs(m[k]*100-float(row[k]))<1e-10
            assert m['confusion_matrix']==logged['metrics'][kind]['confusion_matrix']
            for c,name in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
                r=next(r for r in classes if r['arm']==arm and int(r['step'])==step and r['input']==kind and r['class_name']==name)
                for col,key in [('AP','class_AP'),('AUC','class_AUC'),('Precision','class_precision'),('Recall','recall'),('F1','class_F1')]:
                    assert abs(float(r[col])-100*m[key][c])<1e-10
                assert json.loads(r['confusion_row'])==m['confusion_matrix'][c]
assert counter==8 and len(classes)==32 and traces[0]==traces[1]
assert all(np.array_equal(data['CE_ONLY',0][k],data['CE_SUPCON',0][k]) for k in ['ids','labels','single','mean','counts'])
y=data['CE_ONLY',0]['labels'];pred={'START':data['CE_ONLY',0]['mean'].argmax(1)}
for arm in ['CE_ONLY','CE_SUPCON']:pred[arm]=data[arm,147]['mean'].argmax(1)
for target,reference in [('CE_ONLY','START'),('CE_SUPCON','START'),('CE_SUPCON','CE_ONLY')]:
    value=dict(corrected=int(((pred[target]==y)&(pred[reference]!=y)).sum()),new_errors=int(((pred[target]!=y)&(pred[reference]==y)).sum()),changed=int((pred[target]!=pred[reference]).sum()))
    assert value==summary['changes'][target+'_vs_'+reference]
status=dict(state='COMPLETED_SERVER_AND_LOCAL_VERIFIED',archive_files=len(manifest),archive_sha256=sha(archive),
    overall_metric_rows_recomputed=8,per_class_rows_recomputed=32,paired_actual_augmented_batches=147,
    adapter_checkpoint_file_hashes_verified=True,checkpoint_tensor_check='CPU server verification; no local torch',
    independent_numpy_metric_source=str(old),independent_numpy_metric_source_sha256=sha(old),
    correct=summary['correct'],candidate_passed=summary['candidate_passed'],
    source_review='source/checkpoint/arrays/paired-batch provenance pass',
    logic_review='same trained start + same extra budget; fixed147; ranking vs corrections; baseline vs matched-control trades all disclosed',
    unverified_review='short warmup screen only; exploratory reused79; no optimality/independent generalization/novelty claim',
    total_additional_updates=294,no_test=True,no_followup_training=True)
with (OUT/'local_completion_audit.json').open('x',encoding='utf-8') as f:json.dump(status,f,ensure_ascii=False,indent=2)
print(json.dumps(status))
print((DEST/'verification/comparison_metrics.csv').read_text(encoding='utf-8-sig'))
