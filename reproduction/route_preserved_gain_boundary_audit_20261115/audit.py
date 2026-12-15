"""Freeze observed gains; inspect label-free boundary geometry. No model or training."""
from pathlib import Path
from fractions import Fraction
import json,csv,hashlib,math,sys,datetime,shutil
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;S=R/'route_affine_mechanism_controls_20261114';H=R/'route_module3_closeout_validation_20261114';D=R/'route_global_scale_bottleneck_audit_20261115'
READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rr):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def prepare():
    old=read(S/'protocol.json');review=read(D/'review/independent_review_receipt.json');assert review['state']=='PASS_INDEPENDENT_INTERVAL_AND_DESCRIPTOR_REVIEW'
    for p,h in review['source_SHA256'].items():assert sha(Path(p))==h,p
    files=[S/'protocol.json',H/'completion/metrics_full.json',H/'final_review/independent_review_receipt.json',D/'review/independent_review_receipt.json',D/'results/per_record_k_intervals.csv',Path(old['sources']['cache']),Path(old['sources']['split']),H/'completion/AFFINE_CONTROL_SEED0/fit_only_calibration.json']
    for sub in ['fit488','internal122']:files.extend([S/'run'/f'{sub}_predictions.npz',H/'completion'/f'{sub}_terminal_predictions.npz'])
    shutil.copyfile(S/'interval_helpers.py',P/'interval_helpers.py');files.append(S/'interval_helpers.py')
    save(P/'protocol.json',dict(fixed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='Protect historical observed gains and audit label-free decision-boundary risk',cache=old['sources']['cache'],split=old['sources']['split'],source_SHA256={str(p):sha(p) for p in files},script_SHA256=sha(Path(__file__)),helper_SHA256=sha(P/'interval_helpers.py'),protected_references=['BASELINE','MLP_SEED0_REFERENCE','AFFINE_CONTROL_SEED0'],preservation='Freeze actual files and correct record identities, not merely a total count. No future candidate replaces protected references until fixed review.',future_candidate_acceptance=['All overall7 metrics >= maximum of protected references per subset','Every classRecall >= protected reference envelope','No formerly correct protected record becomes wrong','Internal correct_count>=112 for net classification improvement; otherwise label sorting-only, not classification improvement','Internal labels only for terminal acceptance, never fitting or selecting thresholds','Old nonlinear stability failure remains failed; best observed reference is not reclassified as proven'],boundary_features=['remaining_k_to_predicted_class_exit_clipped_at1','remaining_fraction_to_raw_endpoint','predicted_class_exit_within_raw_endpoint'],precommitted_analysis='All3 descriptors, no fitted classifier or threshold, fixed fit488/main and internal122 descriptive check; preserve-current-class interval computed without true labels then hash-sealed before outcome analysis',no_model_forward=True,no_training=True,no_parameter_search=True,no_NEW_k_metrics=True,no_Test=True,no_DEV79=True,no_auto_followup=True))
    print('PRESERVATION_PROTOCOL_FIXED')
def pseudo_interval(f,o,g,pred,d):
    from interval_helpers import weight_interval,logit
    L,U,lc,uc,valid=weight_interval(f,o,int(pred));assert valid
    d=float(d)
    if d==0:return 0.,1.,True,True
    q=math.log(float(g[0]))-math.log(float(g[1]));a=(logit(L)-q)/d;b=(logit(U)-q)/d
    if d<0:a,b,lc,uc=b,a,uc,lc
    if a<0:a=0.;lc=True
    if b>1:b=1.;uc=True
    return a,b,lc,uc
def independent_upper(f,o,g,pred,d,k):
    # Competing-class margin roots, independent of the helper's weight-interval conversion.
    upper=1.;closed=True
    for j in range(4):
        if j==pred:continue
        a=float(g[0])*(float(f[pred])-float(f[j]));b=float(g[1])*(float(o[pred])-float(o[j]))
        if a==0 or d==0 or a*d>=0:continue
        ratio=-b/a
        if ratio<=0:continue
        root=math.log(ratio)/float(d)
        if root<k-1e-12:continue
        if root<upper:upper=root;closed=j>pred
        elif root==upper:closed=closed and j>pred
    return upper,closed
def main():
    c=read(P/'protocol.json');assert sha(Path(__file__))==c['script_SHA256'];assert sha(P/'interval_helpers.py')==c['helper_SHA256']
    for p,h in c['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    split=read(Path(c['split']));mt=read(H/'completion/metrics_full.json');k=read(H/'completion/AFFINE_CONTROL_SEED0/fit_only_calibration.json')['kappa']
    out=P/'results';out.mkdir(exist_ok=False);protected=[];contract={};boundaries=[];stored={};maxerr=0.
    with np.load(mark(Path(c['cache'])),allow_pickle=False) as z:
        assert z['steps'][0]==0
        f_all=z['CFP'][0].copy();o_all=z['corrected'][0].copy();g_all=z['route'][0].copy();ids_all=z['ids'].copy()
    for sub,ik,idk in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
        ii=np.asarray(split[ik]);ids=ids_all[ii];assert ids.tolist()==split[idk]
        with np.load(mark(S/'run'/f'{sub}_predictions.npz'),allow_pickle=False) as z:
            assert np.array_equal(ids,z['record_ids'])
            safe=z['COMMON_SAFE_logits'].copy();raw=z['COMMON_RAW_logits'].copy();delta=z['COMMON_RAW_delta'][:,0].copy()
        f,o,g=f_all[ii],o_all[ii],g_all[ii];pred=safe.argmax(1)
        for j,rid in enumerate(ids):
            t=pseudo_interval(f[j],o[j],g[j],int(pred[j]),delta[j]);a,b,lc,uc=t
            assert (k>a or k==a and lc) and (k<b or k==b and uc)
            direct,dc=independent_upper(f[j],o[j],g[j],int(pred[j]),float(delta[j]),k);maxerr=max(maxerr,abs(direct-b));assert dc==uc
            exit_before1=not (b==1. and uc);assert exit_before1==bool(raw[j].argmax()!=pred[j])
            boundaries.append(dict(subset=sub,record_id=str(rid),reference_prediction=int(pred[j]),raw_prediction=int(raw[j].argmax()),current_k=k,prediction_preserving_k_lower=a,prediction_preserving_k_upper=b,lower_closed=lc,upper_closed=uc,remaining_k_to_predicted_class_exit_clipped_at1=b-k,remaining_fraction_to_raw_endpoint=(b-k)/(1-k),predicted_class_exit_within_raw_endpoint=int(exit_before1),true_label_used=False))
        stored[sub]=dict(ids=ids,safe=safe,raw=raw)
    assert maxerr<1e-12
    tab(out/'label_free_boundary_features.csv',boundaries)
    featurehash=sha(out/'label_free_boundary_features.csv')
    save(out/'feature_seal_before_outcome_analysis.json',dict(SHA256=featurehash,uses_true_labels=False,source='Original/corrected branch scores, original route, saved delta and current safe predicted class only',independent_margin_root_max_error=maxerr))
    # True labels are used only below for preserving known gains and retrospective diagnostics.
    with np.load(c['cache'],allow_pickle=False) as z:labels_all=z['labels'].copy()
    diagnostic=[];stats=[]
    for sub,ik,_ in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
        ii=np.asarray(split[ik]);ids=stored[sub]['ids'];y=labels_all[ii]
        with np.load(mark(H/'completion'/f'{sub}_terminal_predictions.npz'),allow_pickle=False) as z:
            assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
            refarrays={n:z[n+'_logits'].copy() for n in c['protected_references']}
        assert np.array_equal(refarrays['AFFINE_CONTROL_SEED0'],stored[sub]['safe'])
        union=np.logical_or.reduce([a.argmax(1)==y for a in refarrays.values()])
        for j in np.where(union)[0]:protected.append(dict(subset=sub,record_id=str(ids[j]),true_label=int(y[j]),correct_in_references=';'.join(n for n,a in refarrays.items() if a[j].argmax()==y[j])))
        contract[sub]=dict(protected_correct_records=int(union.sum()),overall_floors={key:max(mt[sub][n][key] for n in c['protected_references']) for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},class_recall_floors=np.max([mt[sub][n]['recall'] for n in c['protected_references']],axis=0).tolist(),primary_observed_reference='MLP_SEED0_REFERENCE',original_stability_verdict='NO_GO_UNCHANGED',note='Envelope across reference metrics is a protection rule, not the metric vector of a single model')
        safe=stored[sub]['safe'].argmax(1);raw=stored[sub]['raw'].argmax(1);helpful=(safe!=y)&(raw==y);harmful=(safe==y)&(raw!=y)
        br=[r for r in boundaries if r['subset']==sub]
        for j,r in enumerate(br):diagnostic.append(dict(r,true_label=int(y[j]),group='HELPFUL_ADDITIONAL_FLIP' if helpful[j] else 'HARMFUL_ADDITIONAL_FLIP' if harmful[j] else 'OTHER'))
        for name in c['boundary_features']:
            v=np.asarray([float(r[name]) for r in br]);a=v[helpful];b=v[harmful]
            auc=float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b)))
            stats.append(dict(subset=sub,feature=name,n_helpful=len(a),n_harmful=len(b),unflipped_descriptive_AUC=auc,helpful_min=float(a.min()),helpful_median=float(np.median(a)),helpful_max=float(a.max()),harmful_min=float(b.min()),harmful_median=float(np.median(b)),harmful_max=float(b.max()),range_overlap=bool(max(a.min(),b.min())<=min(a.max(),b.max())),not_predictor_validation=True))
    assert sha(out/'label_free_boundary_features.csv')==featurehash
    assert contract['internal122']['protected_correct_records']==111
    tab(out/'protected_correct_records.csv',protected);tab(out/'retrospective_boundary_diagnostics.csv',diagnostic);tab(out/'all_fixed_boundary_descriptor_statistics.csv',stats)
    save(P/'protected_reference_contract.json',dict(status='REFERENCE_PRESERVATION_LOCKED_NOT_A_GENERALIZATION_GUARANTEE',references=c['protected_references'],per_subset=contract,acceptance=c['future_candidate_acceptance'],no_existing_files_replaced=True,protected_records_SHA256=sha(out/'protected_correct_records.csv'),future_candidate_may_not_use_internal_labels_for_fitting=True,DEV79_NOT_RUN=True,Test_NOT_RUN=True))
    assert all(sha(Path(p))==h for p,h in READS.items())
    save(out/'execution_receipt.json',dict(state='COMPLETE_BOUNDARY_AUDIT_AND_GAIN_LOCK',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256=READS,all_old_inputs_unchanged=True,boundary_feature_sealed_without_true_labels=True,boundary_roots_independent_max_error=maxerr,model_forward=0,gradient=0,training_updates=0,new_k_chosen=0,new_candidate_evaluated=False,Test=False,DEV79=False,no_auto_followup=True))
    print(json.dumps(dict(state='COMPLETE',protected_internal=111,reference_floors=contract['internal122']['overall_floors'],descriptor_statistics=stats),ensure_ascii=False,indent=2))
if __name__=='__main__':prepare() if '--prepare' in sys.argv else main()
