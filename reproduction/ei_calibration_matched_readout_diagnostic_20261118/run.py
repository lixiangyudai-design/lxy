"""Fixed leave-group-out diagnostic; closed-form readout fitting, no EI forward.

Calibration97 is now used for diagnostic fitting. Predictions exclude the held
record and known shared-image groups, but are not patient-independent evidence.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, csv, hashlib, time, platform
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

H = Path(__file__).resolve().parent
R = H.parents[1]
S = R/'reproduction/ei_correction_calibration_protocol_20261118'
P = R/'reproduction/ei_calibration_error_repairability_20261118'
M = R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'
sys.path.insert(0, str(M.parent))
from single_label_metrics import evaluate, CLASS_NAMES

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name, value):
    with (H/name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
def textfile(name, value):
    with (H/name).open('x', encoding='utf-8') as f:
        f.write(value)
def table(name, rows):
    assert rows
    with (H/name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probabilities(z):
    p = np.exp(z-z.max(1, keepdims=True));return p/p.sum(1, keepdims=True)

PROTOCOL = dict(
    date='2026-11-18', purpose='Distinguish score rereading from a fixed compressed CLS rereading',
    source='new original EI trained on 390 only; no MSRA',
    fitting_pool='97 upstream-excluded records; diagnostic fitting, not untouched evaluation',
    evaluation='leave one connected record/image group out; each prediction excludes its group',
    groups='shared exact path or existing known exact-file/decoded-pixel duplicate mapping only; not patient groups',
    conditions=['original_mean_reference', 'SCORE8_RIDGE', 'CLS_PCA8_RIDGE'],
    score_input='concatenate original CFP and mean OCT four-class logits, shape [N,8]',
    cls_input='concatenate original CFP and mean OCT postnorm CLS, shape [N,1536]; training-fold-only centered PCA to 8',
    preprocessing='each 8D input independently centered and population-standardized using fitting fold only',
    readout='min ||X W + b - onehot(y)||_F^2 + 1.0 ||W||_F^2; unpenalized intercept',
    fitted_head_parameters=8*4+4, ridge_alpha=1.0,
    weighting='equal unique records; no balancing or resampling',
    alpha_reason='one fixed conventional unit ridge penalty; not selected against any results',
    matching='same eight supervised input dimensions, 36 supervised head coefficients, targets, exclusions and penalty',
    capacity_limitation='PCA is additional unsupervised fitted preprocessing; raw information/compression differs, so total pipelines are not exactly equal-capacity',
    metrics='existing evaluate, softmax exactly once on readout scores; ridge scores are not calibrated class probabilities',
    baseline='cached native mean logits, 77/97; descriptive reference without ridge fitting',
    forbidden=['original-model forward', 'backward', 'optimizer', 'GPU', 'development122 arrays', 'Test', 'parameter search', 'historical file mutation'],
    stop='finish these two fixed readouts and report all gains and harms; no new module or extra configuration',
    inference_limits=['not proof of feature absence if PCA8 fails', 'not proof of added information if both readouts gain similarly',
                      'not independent generalization', 'not a new deployed correction model', 'dry has only three records'])

def preprocess(train, test, pca=False):
    center = train.mean(0)
    a = train-center;b = test-center
    explained = None
    eigvals = None
    if pca:
        # Dual PCA: components are determined strictly by the fitting records.
        gram = a@a.T
        eigvals, u = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order];u = u[:, order]
        assert eigvals[7] > 1e-12*eigvals[0], 'Fewer than eight reliable PCA directions'
        components = a.T@u[:, :8]/np.sqrt(eigvals[:8])[None, :]
        assert np.allclose(components.T@components, np.eye(8), atol=1e-9, rtol=0)
        a = a@components;b = b@components
        explained = float(eigvals[:8].sum()/np.maximum(eigvals, 0).sum())
    mean = a.mean(0)
    scale = a.std(0, ddof=0)
    assert np.all(scale>1e-12)
    a = (a-mean)/scale;b = (b-mean)/scale
    assert a.shape[1] == b.shape[1] == 8
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a, b, explained

def ridge(x, target):
    bias = target.mean(0)
    lhs = x.T@x+np.eye(8)
    rhs = x.T@(target-bias)
    w = np.linalg.solve(lhs, rhs)
    error = float(np.max(np.abs(lhs@w-rhs)))
    assert error<1e-9
    assert w.shape==(8,4) and bias.shape==(4,)
    return w, bias, error

def main():
    start = time.perf_counter()
    save('protocol_locked.json', PROTOCOL)  # Written before reading predictions/fitting.
    inputs = [S/'verified_download/calibration97_outputs.npz',
              S/'verified_download/calibration_export_completed.json', S/'split_execution.json',
              S/'collections/calibration97/anno.txt', S/'known_duplicates.json',
              P/'全部97条证据与可修正性.csv', P/'summary.json', M]
    before = {str(p):sha(p) for p in inputs}
    receipt = read(inputs[1]);split = read(inputs[2])
    assert before[str(inputs[0])] == receipt['outputs_SHA256']['calibration97_outputs.npz']
    assert receipt['checkpoint_SHA256']=='6d2c61ceaeadece3743fc4fd97eca78b909cb30c93878d438bf26fff7d213bee'
    z = dict(np.load(inputs[0], allow_pickle=False))
    ids=z['ids'].tolist();y=z['labels'].astype(int);n=len(y)
    assert n==97 and ids==split['calibration_ids'] and len(set(ids))==97
    assert not set(ids)&set(split['upstream_ids']+split['development_ids']+split['quarantine_ids'])
    ann=[r.rsplit('\t',1) for r in inputs[3].read_text(encoding='utf-8-sig').splitlines() if r.strip()]
    assert [a for a,b in ann]==ids and [CLASS_NAMES.index(b) for a,b in ann]==y.tolist()
    assert np.array_equal(np.diff(z['offsets']),z['counts'])
    assert z['CFP_CLS'].shape==z['OCT_mean_CLS'].shape==(97,768)
    assert np.array_equal(z['CFP']*z['route'][:,0,None]+z['OCT_mean']*z['route'][:,1,None],z['mean'])
    assert int((z['mean'].argmax(1)==y).sum())==77
    with inputs[5].open(encoding='utf-8-sig', newline='') as f:
        evidence = list(csv.DictReader(f))
    assert [r['record_id'] for r in evidence]==ids
    assert [CLASS_NAMES.index(r['true_class']) for r in evidence]==y.tolist()
    parents=list(range(n))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(i,j):
        parents[root(j)]=root(i)
    recordpaths=[set(r.split(',')[0].split()+r.split(',')[1].split()) for r in ids]
    for i in range(n):
        for j in range(i):
            if recordpaths[i]&recordpaths[j]:union(i,j)
    for group in read(inputs[4]):
        affected=[i for i,paths in enumerate(recordpaths) if paths&set(group['paths'])]
        for j in affected[1:]:union(affected[0],j)
    groups=np.array([root(i) for i in range(n)])
    arrays={'SCORE8_RIDGE':np.concatenate([z['CFP'],z['OCT_mean']],axis=1).astype(np.float64),
            'CLS_PCA8_RIDGE':np.concatenate([z['CFP_CLS'],z['OCT_mean_CLS']],axis=1).astype(np.float64)}
    assert all(np.isfinite(a).all() for a in arrays.values())
    pred_scores={k:np.full((n,4),np.nan) for k in arrays}
    foldrows=[]
    targets=np.eye(4)[y]
    # No held-out label is passed to preprocessing or fitting.
    with threadpool_limits(limits=1):
        for fold,gid in enumerate(np.unique(groups)):
            train=np.flatnonzero(groups!=gid);test=np.flatnonzero(groups==gid)
            assert not set(train)&set(test) and set(y[train])=={0,1,2,3}
            trpaths=set().union(*(recordpaths[i] for i in train));tepaths=set().union(*(recordpaths[i] for i in test))
            assert not trpaths&tepaths
            for condition,data in arrays.items():
                x,xt,ev=preprocess(data[train],data[test],pca=condition=='CLS_PCA8_RIDGE')
                w,b,err=ridge(x,targets[train]);score=xt@w+b
                assert np.isfinite(score).all()
                pred_scores[condition][test]=score
                foldrows.append(dict(fold=fold,condition=condition,fit_N=len(train),excluded_N=len(test),
                    held_record_ids=json.dumps([ids[i] for i in test]),
                    fit_record_ids_SHA256=hashlib.sha256('\n'.join(ids[i] for i in train).encode()).hexdigest(),
                    fit_class_counts=json.dumps(np.bincount(y[train],minlength=4).tolist()),
                    supervised_head_parameters=w.size+b.size,
                    pca_explained_variance_ratio=ev if ev is not None else 'NOT_APPLICABLE',
                    normal_equation_max_abs_residual=err,heldout_in_fit=False))
    assert all(np.isfinite(a).all() for a in pred_scores.values())
    # Independent library solver equality for one fully excluded fold.
    from sklearn.linear_model import Ridge
    t=np.flatnonzero(groups!=groups[0]);q=np.flatnonzero(groups==groups[0])
    verification=[]
    for name,data in arrays.items():
        x,xt,_=preprocess(data[t],data[q],pca=name=='CLS_PCA8_RIDGE')
        oracle=Ridge(alpha=1.0,fit_intercept=True,solver='cholesky').fit(x,targets[t]).predict(xt)
        delta=float(np.max(np.abs(oracle-pred_scores[name][q])))
        assert delta<1e-10
        verification.append(dict(condition=name,independent_sklearn_max_abs_delta=delta))
    conditions={'original_mean_reference':z['mean'].astype(np.float64), **pred_scores}
    basepred=conditions['original_mean_reference'].argmax(1);basecorrect=basepred==y
    metrics=[];perclass=[];samples=[];coverage=[]
    for name,score in conditions.items():
        result=evaluate(score,y)['metrics']['softmax'];p=score.argmax(1);ok=p==y
        metrics.append(dict(condition=name,N=n,correct=int(ok.sum()),
            corrected_vs_mean=int((ok&~basecorrect).sum()),new_errors_vs_mean=int((~ok&basecorrect).sum()),
            **{k:result[k] for k in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']}))
        for c,classname in enumerate(CLASS_NAMES):
            mask=y==c
            perclass.append(dict(condition=name,class_name=classname,support=int(mask.sum()),correct=int((mask&ok).sum()),
                Precision=result['class_precision'][c],Recall=result['recall'][c],F1=result['class_F1'][c],
                AP=result['class_AP'][c],AUC=result['class_AUC'][c],confusion_row=json.dumps(result['confusion_matrix'][c]),
                corrected_vs_mean=int((mask&ok&~basecorrect).sum()),new_errors_vs_mean=int((mask&~ok&basecorrect).sum())))
        for bucket in sorted(set(r['repairability_bucket'] for r in evidence)):
            mask=np.array([r['repairability_bucket']==bucket for r in evidence])
            coverage.append(dict(condition=name,previous_error_geometry=bucket,N=int(mask.sum()),correct=int((mask&ok).sum()),
                corrected_vs_mean=int((mask&ok&~basecorrect).sum()),new_errors_vs_mean=int((mask&~ok&basecorrect).sum())))
    for i,rid in enumerate(ids):
        row=dict(record_id=rid,true_class=CLASS_NAMES[y[i]],K=int(z['counts'][i]),
                 previous_geometry=evidence[i]['repairability_bucket'],fit_excluded_group=int(groups[i]))
        for name,score in conditions.items():
            p=int(score[i].argmax());pr=probabilities(score[i:i+1])[0]
            row[name+'_prediction']=CLASS_NAMES[p];row[name+'_correct']=bool(p==y[i])
            row[name+'_scores']=json.dumps(score[i].tolist());row[name+'_softmax']=json.dumps(pr.tolist())
            row[name+'_true_margin']=float(score[i,y[i]]-max(score[i,c] for c in range(4) if c!=y[i]))
            row[name+'_change']=('CORRECTED' if p==y[i] and not basecorrect[i] else 'NEW_ERROR' if p!=y[i] and basecorrect[i] else 'UNCHANGED_CORRECT' if p==y[i] else 'STILL_ERROR')
        row['CLS_only_correct_vs_SCORE']=bool(pred_scores['CLS_PCA8_RIDGE'][i].argmax()==y[i] and pred_scores['SCORE8_RIDGE'][i].argmax()!=y[i])
        row['SCORE_only_correct_vs_CLS']=bool(pred_scores['SCORE8_RIDGE'][i].argmax()==y[i] and pred_scores['CLS_PCA8_RIDGE'][i].argmax()!=y[i])
        samples.append(row)
    table('完整指标.csv',metrics);table('逐类指标与混淆矩阵.csv',perclass)
    table('逐记录读出对照.csv',samples);table('原20条错误与新增错误.csv',[r for i,r in enumerate(samples) if not basecorrect[i] or any(not r[k+'_correct'] for k in pred_scores)])
    table('原错误几何覆盖.csv',coverage);table('逐折拟合与隔离核验.csv',foldrows)
    with (H/'leave_group_out_predictions.npz').open('xb') as f:
        np.savez_compressed(f,ids=z['ids'],labels=y,groups=groups,**conditions)
    differences=dict(CLS_only_correct=sum(r['CLS_only_correct_vs_SCORE'] for r in samples),
                     SCORE_only_correct=sum(r['SCORE_only_correct_vs_CLS'] for r in samples),
                     prediction_disagreements=int((pred_scores['CLS_PCA8_RIDGE'].argmax(1)!=pred_scores['SCORE8_RIDGE'].argmax(1)).sum()))
    after={str(p):sha(p) for p in inputs};assert before==after
    save('source_manifest.json',dict(inputs_SHA256=before,inputs_unchanged=True,
        checkpoint_SHA256=receipt['checkpoint_SHA256'],source_state_SHA256=receipt['source_state_SHA256'],
        class_order=CLASS_NAMES,read_arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in z.items()}))
    summary=dict(status='COMPLETE_DIAGNOSTIC_FIT_STOPPED',N=n,groups=len(np.unique(groups)),
        metrics=metrics,CLS_vs_SCORE=differences,independent_solver_check=verification,
        PCA8_retained_variance_min=min(r['pca_explained_variance_ratio'] for r in foldrows if r['condition']=='CLS_PCA8_RIDGE'),
        PCA8_retained_variance_max=max(r['pca_explained_variance_ratio'] for r in foldrows if r['condition']=='CLS_PCA8_RIDGE'),
        no_patient_independence_claim=True,all97_participated_in_other_folds_fitting=True,new_upstream_training=False,
        original_model_forward=False,backward=False,optimizer=False,GPU=False,development122=False,Test=False,
        inputs_unchanged=True,seconds=time.perf_counter()-start)
    save('summary.json',summary)
    save('execution_log.json',dict(status=summary['status'],command='D:/python/python.exe '+str(H/'run.py'),
        actual_read_files=list(before),steps=['source and alignment checks','fixed group exclusions','97 or fewer grouped fits per arm','independent solver check','unified softmax evaluation'],
        protocol_SHA256=sha(H/'protocol_locked.json'),versions=dict(python=platform.python_version(),numpy=np.__version__),seconds=summary['seconds'],
        original_model_or_checkpoint_loaded=False,parameter_fitting='YES: diagnostic ridge heads and unsupervised PCA; no original EI updates',
        forbidden_access_or_updates=False,errors=[]))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
