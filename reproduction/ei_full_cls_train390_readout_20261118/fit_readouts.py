"""Two fixed closed-form heads fitted only on new upstream390; no PCA/search."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,csv,time,hashlib,platform
import numpy as np
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent;R=H.parents[1]
S=H.parent/'ei_correction_calibration_protocol_20261118'
sys.path.insert(0,str(R/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,v):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    assert rows
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(z):
    p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)

def main():
    start=time.perf_counter();p=read(H/'protocol_locked.json')
    inputs=[H/'protocol_locked.json',H/'verified_download/train390_outputs.npz',H/'verified_download/export_completed.json',
        S/'verified_download/calibration97_outputs.npz',S/'verified_download/calibration_export_completed.json',
        S/'split_execution.json',S/'collections/upstream_unique/anno.txt',S/'collections/calibration97/anno.txt',
        S/'known_duplicates.json',R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py']
    hashes={str(q):sha(q) for q in inputs};trreceipt=read(inputs[2]);careceipt=read(inputs[4]);split=read(inputs[5])
    assert hashes[str(inputs[1])]==trreceipt['cache_SHA256']
    assert hashes[str(inputs[3])]==p['calibration_cache_SHA256']==careceipt['outputs_SHA256']['calibration97_outputs.npz']
    assert hashes[str(inputs[5])]==p['source_split_SHA256'] and hashes[str(inputs[6])]==p['train_unique_annotation_SHA256']
    for receipt in [trreceipt,careceipt]:
        assert receipt['checkpoint_SHA256']==p['checkpoint_SHA256']
        assert receipt.get('state_SHA256',receipt.get('source_state_SHA256'))==p['state_SHA256']
    assert trreceipt['original_parameters_and_buffers_unchanged'] and trreceipt['original_gradients_none'] and trreceipt['all_eval']
    tr=dict(np.load(inputs[1],allow_pickle=False));ca=dict(np.load(inputs[3],allow_pickle=False))
    assert tr['ids'].tolist()==split['upstream_ids'] and ca['ids'].tolist()==split['calibration_ids']
    assert len(tr['ids'])==390 and len(ca['ids'])==97 and not set(tr['ids'])&set(ca['ids'])
    assert not (set(tr['ids'])|set(ca['ids']))&set(split['development_ids']+split['quarantine_ids'])
    paths={}
    for name,z,annotation in [('fit390',tr,inputs[6]),('calibration97',ca,inputs[7])]:
        ann=[row.rsplit('\t',1) for row in annotation.read_text(encoding='utf-8-sig').splitlines() if row.strip()]
        assert [r for r,c in ann]==z['ids'].tolist() and [CLASS_NAMES.index(c) for r,c in ann]==z['labels'].tolist()
        assert len(set(z['ids']))==len(z['ids']) and z['CFP_CLS'].shape==z['OCT_mean_CLS'].shape==(len(z['ids']),768)
        assert all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f')
        assert np.array_equal(z['CFP']*z['route'][:,0,None]+z['OCT_mean']*z['route'][:,1,None],z['mean'])
        paths[name]={v for rid in z['ids'] for part in rid.split(',') for v in part.split()}
    assert not paths['fit390']&paths['calibration97']
    for group in read(inputs[8]):
        assert not (set(group['paths'])&paths['fit390'] and set(group['paths'])&paths['calibration97'])
    assert int((ca['mean'].argmax(1)==ca['labels']).sum())==77
    save('fit_started.json',dict(protocol_SHA256=hashes[str(inputs[0])],train=390,evaluation=97,
        algorithm='two closed-form solutions, no optimizer or original model',calibration_labels_used_for_fitting=False))
    scores={'fit390':{'original_mean_reference':tr['mean'].astype(np.float64)},'calibration97':{'original_mean_reference':ca['mean'].astype(np.float64)}}
    fitted=[]
    with threadpool_limits(limits=1):
        for condition,keys in [('SCORE8_RIDGE',['CFP','OCT_mean']),('FULL_CLS1536_RIDGE',['CFP_CLS','OCT_mean_CLS'])]:
            raw=np.concatenate([tr[k] for k in keys],axis=1).astype(np.float64)
            rawca=np.concatenate([ca[k] for k in keys],axis=1).astype(np.float64)
            center=raw.mean(0);sd=raw.std(0,ddof=0);constant=sd<=1e-12;sd[constant]=1
            x=(raw-center)/sd;xt=(rawca-center)/sd
            target=np.eye(4)[tr['labels']];bias=target.mean(0);t=target-bias
            d=x.shape[1]
            if d<=len(x):w=np.linalg.solve(x.T@x+np.eye(d),x.T@t)
            else:w=x.T@np.linalg.solve(x@x.T+np.eye(len(x)),t)
            assert w.size+bias.size==p['parameter_counts'][condition]
            residual=x.T@(x@w-t)+w
            relative_residual=float(np.max(np.abs(residual))/(1+np.max(np.abs(x.T@t))))
            assert relative_residual<1e-8 and np.isfinite(w).all()
            train_prediction=x@w+bias;cal_prediction=xt@w+bias
            # Separate implementation, same fixed objective, not a new candidate.
            from sklearn.linear_model import Ridge
            independent=Ridge(alpha=1.0,fit_intercept=True,solver='cholesky').fit(x,target)
            max_delta=float(np.max(np.abs(independent.predict(xt)-cal_prediction)))
            assert max_delta<1e-8
            scores['fit390'][condition]=train_prediction;scores['calibration97'][condition]=cal_prediction
            eig=np.linalg.eigvalsh(x@x.T);eig=np.maximum(eig,0)
            effective_df=float(np.sum(eig/(eig+1)))
            with (H/(condition+'_head.npz')).open('xb') as f:
                np.savez_compressed(f,weight=w,bias=bias,feature_center=center,feature_scale=sd)
            fitted.append(dict(condition=condition,supervised_parameters=int(w.size+bias.size),feature_dimensions=d,
                constant_coordinates=int(constant.sum()),penalty=1.,effective_feature_degrees_of_freedom=effective_df,
                relative_normal_equation_residual=relative_residual,independent_solver_max_abs_delta=max_delta,
                fitting_class_counts=np.bincount(tr['labels'],minlength=4).tolist(),training_labels_only=True))
    # Calibration labels are used below only for endpoint evaluation.
    overall=[];perclass=[];records=[]
    for scope,z in [('fit390',tr),('calibration97',ca)]:
        y=z['labels'];base=scores[scope]['original_mean_reference'].argmax(1);baseok=base==y
        payload=dict(ids=z['ids'],labels=y)
        for condition,sc in scores[scope].items():
            payload[condition]=sc
            m=evaluate(sc,y)['metrics']['softmax'];pred=sc.argmax(1);ok=pred==y
            overall.append(dict(scope=scope,condition=condition,N=len(y),correct=int(ok.sum()),
                corrections=int((ok&~baseok).sum()),new_errors=int((~ok&baseok).sum()),
                **{k:m[k] for k in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']}))
            for c,classname in enumerate(CLASS_NAMES):
                mask=y==c
                perclass.append(dict(scope=scope,condition=condition,class_name=classname,support=int(mask.sum()),
                    correct=int((mask&ok).sum()),Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],
                    AP=m['class_AP'][c],AUC=m['class_AUC'][c],confusion_row=json.dumps(m['confusion_matrix'][c]),
                    corrections=int((mask&ok&~baseok).sum()),new_errors=int((mask&~ok&baseok).sum())))
        for i,rid in enumerate(z['ids']):
            row=dict(scope=scope,record_id=rid,true_class=CLASS_NAMES[y[i]],K=int(z['counts'][i]))
            for condition,sc in scores[scope].items():
                pred=int(sc[i].argmax());ok=pred==y[i]
                row[condition+'_prediction']=CLASS_NAMES[pred];row[condition+'_scores']=json.dumps(sc[i].tolist())
                row[condition+'_softmax']=json.dumps(prob(sc[i:i+1])[0].tolist())
                row[condition+'_change']=('CORRECTED' if ok and not baseok[i] else 'NEW_ERROR' if not ok and baseok[i] else 'UNCHANGED_CORRECT' if ok else 'STILL_ERROR')
            records.append(row)
        with (H/(scope+'_predictions.npz')).open('xb') as f:np.savez_compressed(f,**payload)
    table('完整指标.csv',overall);table('逐类指标与混淆矩阵.csv',perclass)
    table('逐记录预测变化.csv',records);table('读出拟合审计.csv',[{k:json.dumps(v) if isinstance(v,list) else v for k,v in q.items()} for q in fitted])
    m={r['condition']:r for r in overall if r['scope']=='calibration97'}
    cs={r['condition']:[q['Recall'] for q in perclass if q['scope']=='calibration97' and q['condition']==r['condition']] for r in m.values()}
    decisions={}
    for condition in ['SCORE8_RIDGE','FULL_CLS1536_RIDGE']:
        checks=dict(correct_protected=m[condition]['correct']>=m['original_mean_reference']['correct'],
            mAP_protected=m[condition]['mAP']>=m['original_mean_reference']['mAP'],
            MacroF1_protected=m[condition]['F1']>=m['original_mean_reference']['F1'],
            all_class_recalls_protected=all(a>=b for a,b in zip(cs[condition],cs['original_mean_reference'])))
        decisions[condition]=dict(checks=checks,development_screen_pass=all(checks.values()))
    cp=scores['calibration97']['FULL_CLS1536_RIDGE'].argmax(1);sp=scores['calibration97']['SCORE8_RIDGE'].argmax(1);y=ca['labels']
    summary=dict(status='COMPLETE_FIXED_DIAGNOSTIC_STOPPED',train_N=390,calibration_N=97,
        class_order=CLASS_NAMES,calibration_metrics=list(m.values()),decisions=decisions,
        CLS_vs_SCORE=dict(CLS_only_correct=int(((cp==y)&(sp!=y)).sum()),SCORE_only_correct=int(((sp==y)&(cp!=y)).sum()),prediction_disagreements=int((cp!=sp).sum())),
        fit_details=fitted,original_model_forward_in_fitting=False,original_model_updated=False,calibration_labels_fitted=False,
        no_patient_independence_claim=True,development122=False,Test=False,fit_seconds=time.perf_counter()-start)
    assert all(sha(Path(q))==digest for q,digest in hashes.items())
    save('source_manifest.json',dict(input_SHA256=hashes,source_model_checkpoint_SHA256=p['checkpoint_SHA256'],inputs_unchanged=True,
        arrays={scope:{k:dict(shape=list(a.shape),dtype=str(a.dtype)) for k,a in z.items()} for scope,z in [('fit390',tr),('calibration97',ca)]}))
    save('fit_completed.json',summary)
    print(json.dumps(summary,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
