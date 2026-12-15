"""Four precommitted component conditions, saved arrays only; no torch."""
from pathlib import Path
import hashlib,json,csv,time
import numpy as np
from sklearn.metrics import roc_auc_score
from single_label_metrics import evaluate
P=Path(__file__).resolve().parent;R=P.parent;A=R/'trust4conflict_prior_anchor_repair_20261114';O=R/'trust4conflict_referral_learnability_control_20261114';READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p,keys):
    READS[str(p)]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in keys}
def save(n,x):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
protocol=read(P/'protocol.json');d=read(A/'completed.json');verification=read(A/'independent_verification.json');assert verification['state']=='PASS'
z=arr(A/'predictions_TRAIN_SOURCE_ONLY.npz',['ids','labels','fit_indices','holdout_indices','targets','anchored_reliability'])
prior_path=O/'predictions_TRAIN_SOURCE_ONLY.npz';assert sha(prior_path)==d['source_SHA256'][str(prior_path)]
b=arr(prior_path,['ids','labels','fit_indices','holdout_indices','branch_scores','MAX_SOFTMAX','target_correctness'])
assert all(np.array_equal(z[k],b[k]) for k in ['ids','labels','fit_indices','holdout_indices']) and np.array_equal(z['targets'],b['target_correctness'])
npz=Path(next(p for p in d['source_SHA256'] if p.endswith('train_endpoint_diagnostics.npz')));assert sha(npz)==d['source_SHA256'][str(npz)]
baseline=arr(npz,['ids','labels','steps','CFP','corrected','route','prediction'])
assert baseline['steps'][0]==0 and all(np.array_equal(baseline[k],z[k]) for k in ['ids','labels'])
scores=b['branch_scores'];g=baseline['route'][0];assert np.array_equal(scores,np.stack([baseline['CFP'][0],baseline['corrected'][0]],1))
logits0=(scores*g[:,:,None]).sum(1);assert np.array_equal(logits0,baseline['prediction'][0])
pm=b['MAX_SOFTMAX'];qa=z['anchored_reliability'];y=z['labels'];target=z['targets'].astype(bool)
assert pm.shape==qa.shape==(610,2) and np.isfinite(qa).all()
conditions={'PRIOR_ONLY':pm,'CFP_ONLY_ANCHORED':np.stack([qa[:,0],pm[:,1]],1),'OCT_ONLY_ANCHORED':np.stack([pm[:,0],qa[:,1]],1),'BOTH_ANCHORED':qa}
routes={};logits={};pred={};selected={}
for name,q in conditions.items():
    factor=q/pm;gf,go=g[:,0],g[:,1];af,ao=factor[:,0],factor[:,1];den=gf*af+go*ao
    assert (den>0).all();shift=gf*go*(af-ao)/den;routes[name]=np.stack([gf+shift,go-shift],1)
    assert np.isfinite(routes[name]).all() and (routes[name]>=0).all()
    logits[name]=(scores*routes[name][:,:,None]).sum(1);pred[name]=logits[name].argmax(1);selected[name]=(q[:,0]<=q[:,1]).astype(int)
assert np.array_equal(routes['PRIOR_ONLY'],g) and np.array_equal(logits['PRIOR_ONLY'],logits0)
metrics=[];selection=[];rel=[];detail=[];classwise=[];cases=[];cms={};aggregate=[]
v={name:pred[name]==y for name in conditions};base=v['PRIOR_ONLY']
phiF=.5*((v['CFP_ONLY_ANCHORED'].astype(int)-base)+(v['BOTH_ANCHORED'].astype(int)-v['OCT_ONLY_ANCHORED']))
phiO=.5*((v['OCT_ONLY_ANCHORED'].astype(int)-base)+(v['BOTH_ANCHORED'].astype(int)-v['CFP_ONLY_ANCHORED']))
assert np.array_equal(phiF+phiO,v['BOTH_ANCHORED'].astype(int)-base)
for sn,ix in [('fit488',z['fit_indices']),('internal_development122',z['holdout_indices'])]:
    single=ix[target[ix,0]!=target[ix,1]];basegood=target[single,selected['PRIOR_ONLY'][single]]
    for name,q in conditions.items():
        m=evaluate(logits[name][ix],y[ix])['metrics']['softmax'];cms[sn+'/'+name]=m['confusion_matrix']
        metrics.append(dict(split=sn,condition=name,N=len(ix),correct=int(v[name][ix].sum()),corrected_vs_original=int((v[name][ix]&~base[ix]).sum()),new_errors_vs_original=int((~v[name][ix]&base[ix]).sum()),mAP=m['mAP'],mAUC=m['mAUC'],mS2=m['mS2'],MacroPrecision=m['Precision'],MacroRecall=m['Recall'],MacroF1=m['F1'],Accuracy=m['accuracy']))
        good=target[single,selected[name][single]]
        selection.append(dict(split=sn,condition=name,N=len(single),selected_correct=int(good.sum()),gained_vs_prior=int((good&~basegood).sum()),lost_vs_prior=int((~good&basegood).sum())))
        for j,bn in enumerate(['CFP','OCT_ROBUST']):rel.append(dict(split=sn,condition=name,branch=bn,Brier=float(np.mean((q[ix,j].astype(float)-target[ix,j])**2)),AUROC=float(roc_auc_score(target[ix,j],q[ix,j]))))
        for c in range(4):
            ci=ix[y[ix]==c];classwise.append(dict(split=sn,condition=name,true_class=c,N=len(ci),correct=int(v[name][ci].sum()),recall=m['recall'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],precision=m['class_precision'][c],F1=m['class_F1'][c],corrected=int((v[name][ci]&~base[ci]).sum()),new_errors=int((~v[name][ci]&base[ci]).sum())))
    aggregate.append(dict(split=sn,CFP_only_gain_cancelled_when_OCT_added=int((~base[ix]&v['CFP_ONLY_ANCHORED'][ix]&~v['BOTH_ANCHORED'][ix]).sum()),OCT_only_gain_cancelled_when_CFP_added=int((~base[ix]&v['OCT_ONLY_ANCHORED'][ix]&~v['BOTH_ANCHORED'][ix]).sum()),CFP_Shapply_sum=float(phiF[ix].sum()),OCT_Shapply_sum=float(phiO[ix].sum()),both_net_correct=int(v['BOTH_ANCHORED'][ix].sum()-base[ix].sum())))
    for i in ix:
        row=dict(split=sn,record_id=str(z['ids'][i]),true_class=int(y[i]),CFP_prediction=int(scores[i,0].argmax()),OCT_prediction=int(scores[i,1].argmax()),CFP_correct=bool(target[i,0]),OCT_correct=bool(target[i,1]),exclusive_correct=bool(target[i,0]!=target[i,1]),CFP_prior=float(pm[i,0]),OCT_prior=float(pm[i,1]),CFP_anchored=float(qa[i,0]),OCT_anchored=float(qa[i,1]),CFP_Shapply=float(phiF[i]),OCT_Shapply=float(phiO[i]))
        for name in conditions:
            row[name+'_selected_branch']=int(selected[name][i]);row[name+'_selected_correct']=bool(target[i,selected[name][i]]);row[name+'_prediction']=int(pred[name][i]);row[name+'_correct']=bool(v[name][i]);row[name+'_OCT_route']=float(routes[name][i,1])
        detail.append(row)
        if any(pred[name][i]!=pred['PRIOR_ONLY'][i] for name in conditions):cases.append(row)
table('multiclass_fusion_metrics.csv',metrics);table('branch_selection_comparison.csv',selection);table('branch_reliability_metrics.csv',rel);table('per_class_fusion_metrics.csv',classwise);table('per_record_four_conditions.csv',detail);table('component_cancellation_summary.csv',aggregate)
if cases:table('classification_changed_cases.csv',cases)
save('confusion_matrices.json',cms)
with (P/'four_condition_logits_TRAIN_SOURCE_ONLY.npz').open('xb') as f:np.savez_compressed(f,ids=z['ids'],labels=y,fit_indices=z['fit_indices'],holdout_indices=z['holdout_indices'],**logits)
assert all(sha(Path(p))==h for p,h in READS.items())
save('execution_receipt.json',dict(state='COMPLETE_OFFLINE_COMPONENT_DIAGNOSIS',inputs_SHA256=READS,original_fusion_cache_bitwise_equal=True,all_four_conditions_reported=True,any_condition_selected_for_deployment=False,parameter_updates=0,model_forward_calls=0,autograd_calls=0,Test_access=False,DEV79=False,elapsed_seconds=time.monotonic()-START,scope='Existing TRAIN-source arrays only; internal122 repeatedly used; no independent validation',holdout_actual_fusion=[r for r in metrics if r['split']=='internal_development122'],holdout_selection=[r for r in selection if r['split']=='internal_development122'],cancellation=aggregate))
print(json.dumps(dict(fusion=[r for r in metrics if r['split']=='internal_development122'],selection=[r for r in selection if r['split']=='internal_development122'],contribution=aggregate),indent=2))
