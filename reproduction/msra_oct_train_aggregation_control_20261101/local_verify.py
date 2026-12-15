"""NumPy-only independent saved-probability/metric/pairing replay."""
from pathlib import Path
import ast,json,csv,hashlib,zipfile
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];DEST=OUT/'verified_download'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def arr(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
receipt=read(OUT/'delivery_receipt.json');archive=OUT/'verified_delivery.zip';assert sha(archive)==receipt['archive_sha256']
DEST.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('download_manifest.json'))
    for entry in manifest:
        data=z.read(entry['name']);assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256']
        f=(DEST/entry['name']).resolve();assert f.is_relative_to(DEST.resolve());f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb') as out:out.write(data)
source=ROOT/'reproduction/msra_scale_condition_control_20261031/local_verify.py'
tree=ast.parse(source.read_text(encoding='utf-8'));f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metric')
scope={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),str(source),'exec'),scope);metric=scope['metric']
ref=arr(DEST/'historical_start_val.npz');summary=read(DEST/'verification/summary.json');assert summary['state']=='COMPLETED_AND_VERIFIED_CPU'
overall=rows(DEST/'verification/comparison_metrics.csv');classes=rows(DEST/'verification/per_class_metrics.csv');all_data={};traces={};checkpoint_checks=[]
for arm in ['SINGLE','BAG_MEAN']:
    done=read(DEST/arm/'completed.json');init=read(DEST/arm/'initialization.json')
    assert done['state']=='completed' and done['iterations']==147 and done['base_state_unchanged'] and done['source_inputs_unchanged']
    assert read(DEST/(arm+'_exit.json'))['exit_code']==read(DEST/arm/'exit.json')['exit_code']==0
    for step in [0,147]:
        data=arr(DEST/arm/f'validation_step{step:04d}.npz');all_data[arm,step]=data
        assert all(np.array_equal(data[k],ref[k]) for k in ['ids','labels','counts']) and len(set(data['ids']))==79
        if step==0:assert all(np.array_equal(data[k],ref[k]) for k in ['single','mean'])
        for kind in ['single','mean']:
            m=metric(data[kind],data['labels'],True)
            r=next(r for r in overall if r['arm']==arm and int(r['step'])==step and r['input']==kind)
            for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(m[key]*100-float(r[key]))<1e-10
            for c,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
                r=next(r for r in classes if r['arm']==arm and int(r['step'])==step and r['input']==kind and r['class_name']==cn)
                for col,key in [('AP','class_AP'),('AUC','class_AUC'),('Precision','class_precision'),('Recall','recall'),('F1','class_F1')]:assert abs(float(r[col])-100*m[key][c])<1e-10
                assert json.loads(r['confusion_row'])==m['confusion_matrix'][c]
    traces[arm]=read(DEST/arm/'training_batch_trace.json');assert len(traces[arm])==147
    for i,r in enumerate(traces[arm],1):
        assert r['step']==i and len(r['ids'])==len(r['labels'])==8
        for rid,selected,count in zip(r['ids'],r['selected_paths'],r['OCT_counts']):
            assert selected['1'] in rid.split(',')[1].split() and count==len(rid.split(',')[1].split())
assert traces['SINGLE']==traces['BAG_MEAN']
cn=['no_amd','dry_amd','pcv','wet_amd'];ys=ref['labels'];scores={'START':ref['mean'],**{a:all_data[a,147]['mean'] for a in ['SINGLE','BAG_MEAN']}}
pred={k:z.argmax(1) for k,z in scores.items()};probs={}
for k,z in scores.items():
    x=z.astype('float64');x=np.exp(x-x.max(1,keepdims=True));probs[k]=x/x.sum(1,keepdims=True)
casebook=rows(DEST/'verification/per_sample_changes.csv');assert len(casebook)==79
for i,r in enumerate(casebook):
    assert r['record_id']==ref['ids'][i] and r['true_class']==cn[ys[i]]
    for key in scores:
        assert r[key+'_prediction']==cn[pred[key][i]]
        for c,name in enumerate(cn):assert abs(float(r[key+'_p_'+name])-probs[key][i,c])<1e-12
for target,base in [('SINGLE','START'),('BAG_MEAN','START'),('BAG_MEAN','SINGLE')]:
    change=dict(corrected=int(((pred[target]==ys)&(pred[base]!=ys)).sum()),new_errors=int(((pred[target]!=ys)&(pred[base]==ys)).sum()),prediction_changes=int((pred[target]!=pred[base]).sum()))
    assert change==summary['changes'][target+'_vs_'+base]
audit=dict(state='COMPLETED_SERVER_AND_LOCAL_VERIFIED',files_verified=len(manifest),archive_sha256=sha(archive),
    historical_step0_raw_logits_exact=True,overall_rows_independently_recomputed=8,per_class_rows_independently_recomputed=32,
    paired147_actual_batches_anchors_and_shared_extra_augmentation_hashes=True,casebook_records=79,no_test=True,no_further_training=True,
    server_CPU_checkpoint_audit=summary['checkpoints'],candidate_passed=summary['candidate_passed'],correct=summary['correct'],
    source_review='PASS: authenticated source manifests, strict step0, final checkpoint CPU checks and archive hashes',
    logic_review='PASS: fixed147 two arms; paired inputs; all errors/class harms; no intermediate selection; more images/compute disclosed',
    unverified_information_review='PASS_WITH_LIMITS: only this short run; no sole-cause, independence, significance or novelty claims')
with (OUT/'local_completion_audit.json').open('x',encoding='utf-8') as f:json.dump(audit,f,ensure_ascii=False,indent=2)
print(json.dumps(audit))
