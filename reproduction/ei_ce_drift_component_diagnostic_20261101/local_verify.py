"""Independent NumPy native-mix/metric/margin replay; no torch or model use."""
from pathlib import Path
import ast,csv,hashlib,json,zipfile
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];DEST=OUT/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def array(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
receipt=read(OUT/'delivery_receipt.json');archive=OUT/'verified_delivery.zip'
assert sha(archive)==receipt['archive_sha256'];DEST.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('download_manifest.json'))
    for entry in manifest:
        data=z.read(entry['name']);assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256']
        p=(DEST/entry['name']).resolve();assert p.is_relative_to(DEST.resolve());p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(data)
done=read(DEST/'capture_completed.json');assert done['state']=='completed' and done['updates']==done['backwards']==0
a=array(DEST/'BASELINE_components.npz');b=array(DEST/'CE147_components.npz');mix=array(DEST/'fixed_mix_native.npz')
for z in [b,mix]:assert all(np.array_equal(a[k],z[k]) for k in ['ids','labels','counts'])
assert len(set(a['ids']))==79
for name,z in [('BASELINE',a),('CE147',b)]:
    ref=array(DEST/('baseline_reference.npz' if name=='BASELINE' else 'ce_reference.npz'))
    assert np.array_equal(ref['mean'],z['fused']) and np.array_equal(ref['single'],z['single'])
    rr=done['conditions'][name]
    assert rr['base_before']==rr['base_after'] and rr['adapter_before']==rr['adapter_after']
    assert rr['all_grads_None'] and rr['all_parameters_frozen'] and rr['all_modules_eval']
    assert np.array_equal(np.concatenate([z['cls_0'],z['cls_1']],1),z['route_input'])
assert all(np.array_equal(a[k],b[k]) for k in ['first_score_0','first_score_1','prompt_0_1','prompt_1_0'])
def round_bf16(x):
    v=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    rounded=(v+np.uint32(0x7fff)+((v>>np.uint32(16)) & np.uint32(1))) & np.uint32(0xffff0000)
    return rounded.view(np.float32)
dt=done['conditions']['BASELINE']['dtypes']
assert dt==done['conditions']['CE147']['dtypes']
def native(g,s):
    product=np.stack([s['score_0'],s['score_1']],1).astype(np.float32)*g['route'][:,:,None].astype(np.float32)
    if dt['route']==dt['score']=='torch.bfloat16':product=round_bf16(product)
    elif dt['route']==dt['score']=='torch.float16':product=product.astype(np.float16).astype(np.float32)
    result=product.sum(1,dtype=np.float32)
    if dt['fused']=='torch.bfloat16':result=round_bf16(result)
    elif dt['fused']=='torch.float16':result=result.astype(np.float16).astype(np.float32)
    return result
for name,g,s in [('A_old_old',a,a),('B_oldroute_newscores',a,b),('C_newroute_oldscores',b,a),('D_new_new',b,b)]:
    assert np.array_equal(native(g,s),mix[name]),name
old=ROOT/'reproduction/msra_scale_condition_control_20261031/local_verify.py'
tree=ast.parse(old.read_text(encoding='utf-8'));function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metric')
scope={'np':np};exec(compile(ast.Module(body=[function],type_ignores=[]),str(old),'exec'),scope);metric=scope['metric']
sources={k:v for k,v in mix.items() if k not in ['ids','labels','counts']}
sources.update(BASELINE_CFP=a['score_0'],BASELINE_OCT=a['score_1'],CE147_CFP=b['score_0'],CE147_OCT=b['score_1'])
metric_rows=rows(DEST/'analysis/fixed_mix_metrics.csv');class_rows=rows(DEST/'analysis/per_class_metrics.csv')
for name,scores in sources.items():
    m=metric(scores,a['labels'],True);r=next(r for r in metric_rows if r['condition']==name)
    for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:assert abs(m[key]*100-float(r[key]))<1e-10
    for c,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
        r=next(r for r in class_rows if r['condition']==name and r['class_name']==cn)
        for col,key in [('AP','class_AP'),('AUC','class_AUC'),('Precision','class_precision'),('Recall','recall'),('F1','class_F1')]:
            assert abs(float(r[col])-100*m[key][c])<1e-10
        assert json.loads(r['confusion_row'])==m['confusion_matrix'][c]
casebook=rows(DEST/'analysis/all79_component_casebook.csv');assert len(casebook)==79
oldg=a['route'].astype('float64');newg=b['route'].astype('float64')
oldscore=np.stack([a['score_0'],a['score_1']],1).astype('float64');newscore=np.stack([b['score_0'],b['score_1']],1).astype('float64')
df=oldg[:,0,None]*(newscore[:,0]-oldscore[:,0]);do=oldg[:,1,None]*(newscore[:,1]-oldscore[:,1]);dr=((newg-oldg)[:,:,None]*newscore).sum(1)
delta=b['fused'].astype('float64')-a['fused'].astype('float64');residual=delta-df-do-dr
cn=['no_amd','dry_amd','pcv','wet_amd']
for i,r in enumerate(casebook):
    assert r['record_id']==a['ids'][i] and cn[a['labels'][i]]==r['true_class']
    y=int(a['labels'][i]);c=cn.index(r['fixed_competitor'])
    for prefix,v in [('delta_CFP_score',df),('delta_OCT_score',do),('delta_route',dr),('native_rounding_residual',residual)]:
        assert abs(float(r[prefix+'_margin'])-(v[i,y]-v[i,c]))<1e-12
    assert abs(float(r['native_total_margin_change'])-(delta[i,y]-delta[i,c]))<1e-12
summary=read(DEST/'analysis/summary.json')
assert summary['new_error_fixed_mix_diagnostic']['branch_sufficient_only']==6
assert sum(r['new_error']=='True' for r in casebook)==6
assert sum(r['actual_prediction_changed']=='True' for r in casebook)==8
status=dict(state='COMPLETED_SERVER_AND_LOCAL_VERIFIED',files_verified=len(manifest),archive_sha256=sha(archive),
    exact_historical_endpoints=True,native_four_mixes_independently_replayed=True,overall_metric_rows=8,per_class_rows=32,
    per_record_margin_decompositions_verified=79,source_review='PASS: known checkpoint/source provenance and exact raw endpoints',
    logic_review='PASS: same fixed79, all errors/corrections, native replay and separate rounding residual',
    unverified_information_review='PASS_WITH_LIMITS: arithmetic attribution only; no unique training cause, repair efficacy or clinical/independent generalization claim',
    optimizer_instances=0,backwards=0,updates=0,no_test=True,no_followup_training=True,
    decision='Branch-score change sufficient for all6 new errors; route change alone causes no prediction changes; inspect OCT evidence protection next')
with (OUT/'local_completion_audit.json').open('x',encoding='utf-8') as f:json.dump(status,f,ensure_ascii=False,indent=2)
print(json.dumps(status))
print((DEST/'analysis/fixed_mix_metrics.csv').read_text(encoding='utf-8-sig'))
