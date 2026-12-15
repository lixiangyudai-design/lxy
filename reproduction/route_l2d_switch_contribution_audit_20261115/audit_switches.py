"""Four fixed saved-output interventions; arithmetic only, no model or fit."""
from pathlib import Path
import csv,hashlib,importlib.util,json,math,time
from datetime import datetime,timezone
import numpy as np

O=Path(__file__).resolve().parent
B=O.parent
P=B/'route_l2d_fixed_action_screen_20261115'
T=time.perf_counter();READS={}
NAMES=['no_amd','dry_amd','pcv','wet_amd']
CONDITIONS=['A_KEEP','B_CLASS_CHANGING_ONLY','C_SAME_CLASS_ONLY','D_FULL_SELECTOR']
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p)
    if p not in READS:READS[p]=h(p)
    return p
def readj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def zj(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(name,x):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(name,rr):
    assert rr,name
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def softmax(z):
    q=np.exp(z.astype(np.float64)-z.max(1,keepdims=True));return q/q.sum(1,keepdims=True)

c=readj(P/'protocol.json');done=readj(P/'run/completed.json');rev=readj(P/'review_receipt.json')
assert done['updates']==200 and done['new_fits']==1 and not done['candidate_screen_passed']
assert rev['state']=='PASS_ONE_SCREEN_SAVED_WEIGHT_METRIC_PROTECTION_REVIEW'
manifest={}
for line in reg(P/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    sh,path=line.split('  ',1);manifest[str(Path(path).resolve())]=sh
def checked(p):
    p=reg(p);assert h(p)==manifest[str(p.resolve())],p;return p
for p in list(READS):
    if p.name!='SHA256SUMS.txt':checked(p)
metricp=checked(P/'single_label_metrics.py')
with (O/'single_label_metrics_snapshot.py').open('xb') as f:f.write(metricp.read_bytes())
spec=importlib.util.spec_from_file_location('existing_metrics',O/'single_label_metrics_snapshot.py');metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
oldmet=readj(checked(P/'run/metrics_full.json'))
protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),
    scope='Four predeclared fixed arithmetic interventions of existing outputs; diagnostic only, never candidate selection',
    mask_definition='Masks depend only on saved adopt action and equality of anchor/proposal argmax, never true labels',
    groups={'A_KEEP':'all anchor outputs',
            'B_CLASS_CHANGING_ONLY':'apply saved adopt action only where anchor/proposal predicted classes differ',
            'C_SAME_CLASS_ONLY':'apply saved adopt action only where anchor/proposal predicted classes agree',
            'D_FULL_SELECTOR':'exact saved200-step selector outputs'},
    analysis=['full and classwise probability metrics','corrections/new errors','marginal shifts and interaction; no additive AP assumption'],
    subsequent_control='Exactly uniform random subset with same adopt count per subset, analytical finite distribution of net correct-count gain; no new random training seeds',
    control_scope='Correct-count control only; random mAP/AUC distribution NOT_RUN, no Monte Carlo',
    metric_convention='Softmax class probabilities, Macro Precision/Recall/F1',
    limitations=['repeated122 internal, not independent','upstream in-sample610','counterfactual outputs not new deployed methods','descriptive conditional random benchmark, not confirmatory significance'],
    forbidden=['training','model forward','autograd','optimizers','new thresholds','new learned rules','DEV79','Test','replace baseline','choose best diagnostic arm'])
wj('protocol.json',protocol)

allmetrics={};overview=[];classes=[];perrecord=[];groupcounts={};ranking=[];arrays={}
max_metric_error=0.;independent=[]
def independent_metric(z,y):
    p=softmax(z);pred=z.argmax(1);cm=np.zeros((4,4),int)
    for a,b in zip(y,pred):cm[a,b]+=1
    tp=np.diag(cm).astype(float);pr=np.divide(tp,cm.sum(0),out=np.zeros(4),where=cm.sum(0)>0);r=tp/cm.sum(1)
    f=np.divide(2*pr*r,pr+r,out=np.zeros(4),where=pr+r>0);tn=len(y)-cm.sum(0)-cm.sum(1)+tp
    sp=tn/(len(y)-cm.sum(1));s=np.divide(2*r*sp,r+sp,out=np.zeros(4),where=r+sp>0)
    aps=[];aucs=[]
    for k in range(4):
        pos=y==k;sc=p[:,k];ix=np.argsort(-sc,kind='stable');v=pos[ix];ss=sc[ix];ends=np.flatnonzero(np.r_[ss[1:]!=ss[:-1],True])
        cum=np.cumsum(v)[ends];rec=cum/pos.sum();aps.append(float(np.dot(np.diff(np.r_[0.,rec]),cum/(ends+1))))
        a=sc[pos][:,None];b=sc[~pos][None,:];aucs.append(float(((a>b).sum()+.5*(a==b).sum())/(a.size*b.size)))
    return dict(mAP=float(np.mean(aps)),mAUC=float(np.mean(aucs)),mS2=float(s.mean()),Precision=float(pr.mean()),Recall=float(r.mean()),F1=float(f.mean()),accuracy=float((pred==y).mean()),
        class_AP=aps,class_AUC=aucs,recall=r.tolist(),class_precision=pr.tolist(),class_F1=f.tolist(),confusion_matrix=cm.tolist())

for subset in ['fit488','internal122']:
    old=zj(checked(c['sources'][subset]));actual=zj(checked(P/f'run/{subset}_predictions.npz'))
    assert np.array_equal(old['record_ids'],actual['record_ids']) and np.array_equal(old['labels'],actual['labels'])
    ids=old['record_ids'];y=old['labels'];z0=old['PROTECTED_ANCHOR_logits'];z1=old['SCORES_PLUS_CLS_RAW_logits'];act=actual['adopt']
    assert act.dtype==np.bool_ and len(set(ids))==len(ids)
    assert np.array_equal(actual['logits'],np.where(act[:,None],z1,z0))
    different=z0.argmax(1)!=z1.argmax(1);md=act&different;ms=act&~different
    assert not (md&ms).any() and np.array_equal(md|ms,act)
    A=z0;D=actual['logits'];out={'A_KEEP':A,'B_CLASS_CHANGING_ONLY':np.where(md[:,None],z1,z0),'C_SAME_CLASS_ONLY':np.where(ms[:,None],z1,z0),'D_FULL_SELECTOR':D}
    assert np.array_equal(out['B_CLASS_CHANGING_ONLY'].argmax(1),D.argmax(1))
    assert np.array_equal(out['C_SAME_CLASS_ONLY'].argmax(1),A.argmax(1))
    if subset=='internal122':assert md.sum()==5 and ms.sum()==28
    if subset=='fit488':assert md.sum()==10 and ms.sum()==161
    b0=A.argmax(1)==y;b1=z1.argmax(1)==y
    groupcounts[subset]=dict(n=len(y),adopted=int(act.sum()),class_changing=int(md.sum()),same_class=int(ms.sum()),
        changing_corrects=int((md&~b0&b1).sum()),changing_harms=int((md&b0&~b1).sum()),
        both_actions_correct_adopted=int((ms&b0&b1).sum()),both_actions_wrong_adopted=int((ms&~b0&~b1).sum()))
    allmetrics[subset]={};probs={}
    for name,z in out.items():
        assert z.shape==(len(y),4) and np.isfinite(z).all()
        met=metric.evaluate(z,y)['metrics']['softmax'];ind=independent_metric(z,y)
        for k,v in ind.items():
            if k=='confusion_matrix':assert v==met[k]
            else:
                err=float(np.max(np.abs(np.asarray(v)-np.asarray(met[k]))));max_metric_error=max(max_metric_error,err);assert err<1e-14
        allmetrics[subset][name]=met;pred=z.argmax(1);probs[name]=softmax(z)
        overview.append(dict(subset=subset,condition=name,n=len(y),switched=int(md.sum()) if name.startswith('B_') else int(ms.sum()) if name.startswith('C_') else int(act.sum()) if name.startswith('D_') else 0,
            **{k:met[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct_count=int((pred==y).sum()),
            corrected_vs_anchor=int((~b0&(pred==y)).sum()),new_errors_vs_anchor=int((b0&(pred!=y)).sum()),
            dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()),diagnostic_only=True))
        for j,cn in enumerate(NAMES):classes.append(dict(subset=subset,condition=name,class_name=cn,n=met['class_support'][j],
            Precision=met['class_precision'][j],Recall=met['recall'][j],F1=met['class_F1'][j],AP=met['class_AP'][j],AUC=met['class_AUC'][j],
            confusion_matrix_row=json.dumps(met['confusion_matrix'][j])))
    # Old endpoints exact; no alternative cache accepted.
    for name,oldname in [('A_KEEP','PROTECTED_ANCHOR'),('D_FULL_SELECTOR','ACTION_SELECTOR')]:
        for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy','class_AP','class_AUC']:
            assert np.array_equal(np.asarray(allmetrics[subset][name][k]),np.asarray(oldmet[subset][oldname][k]))
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
        av,bv,cv,dv=[allmetrics[subset][n][k] for n in CONDITIONS]
        ranking.append(dict(subset=subset,metric=k,B_minus_A=bv-av,C_minus_A=cv-av,D_minus_A=dv-av,
            same_class_conditional_D_minus_B=dv-bv,class_change_conditional_D_minus_C=dv-cv,
            interaction_D_minus_B_minus_C_plus_A=dv-bv-cv+av))
    for j,rid in enumerate(ids):
        row=dict(subset=subset,record_id=str(rid),label=int(y[j]),true_class=NAMES[y[j]],saved_adopt=bool(act[j]),
            anchor_proposal_classes_differ=bool(different[j]),class_changing_switch=bool(md[j]),same_class_switch=bool(ms[j]))
        for name,z in out.items():
            row[name+'_pred']=int(z[j].argmax())
            for k,cn in enumerate(NAMES):row[name+'_logit_'+cn]=float(z[j,k]);row[name+'_prob_'+cn]=float(probs[name][j,k])
        perrecord.append(row)
    with (O/f'{subset}_DIAGNOSTIC_ONLY.npz').open('xb') as f:
        np.savez_compressed(f,record_ids=ids,labels=y,class_changing_mask=md,same_class_mask=ms,**{n+'_logits':z for n,z in out.items()})
    arrays[subset]=dict(ids=ids,y=y,z0=z0,z1=z1,actual=D,act=act,b0=b0,b1=b1)

wc('four_condition_metrics.csv',overview);wc('per_class_metrics.csv',classes);wc('per_record_decomposition.csv',perrecord)
wc('marginal_and_interaction.csv',ranking);wj('group_counts.json',groupcounts);wj('metrics_full.json',allmetrics)

# Proceed to the already-announced adoption-count-matched random reference.
# Exact sampling-without-replacement arithmetic; never fit or alter any action.
randomrows=[];distributions=[]
for subset,a in arrays.items():
    n=len(a['y']);m=int(a['act'].sum());hp=int((~a['b0']&a['b1']).sum());hm=int((a['b0']&~a['b1']).sum());ties=n-hp-hm
    net=int(((a['actual'].argmax(1)==a['y']).sum()-a['b0'].sum()));den=math.comb(n,m);dist={}
    for j in range(hp+1):
        for k in range(hm+1):
            q=m-j-k
            if 0<=q<=ties:
                prob=math.comb(hp,j)*math.comb(hm,k)*math.comb(ties,q)/den
                dist[j-k]=dist.get(j-k,0.)+prob
    total=math.fsum(dist.values());assert abs(total-1)<1e-13
    expectation=math.fsum(k*p for k,p in dist.items());analytic=m*(hp-hm)/n;assert abs(expectation-analytic)<1e-12
    tail=math.fsum(p for k,p in dist.items() if k>=net)
    randomrows.append(dict(subset=subset,n=n,same_adopt_count=m,helpful_opportunities=hp,harmful_opportunities=hm,
        observed_net_gain=net,observed_corrections=int((a['act']&~a['b0']&a['b1']).sum()),observed_new_errors=int((a['act']&a['b0']&~a['b1']).sum()),
        random_expected_corrections=m*hp/n,random_expected_new_errors=m*hm/n,random_expected_net_gain=analytic,
        fraction_uniform_random_subsets_reaching_at_least_observed_net_gain=tail,
        interpretation='descriptive exact random-subset benchmark only; reused data, not confirmatory p-value',
        random_AP_AUC_distribution='NOT_RUN'))
    for gain,p in sorted(dist.items()):distributions.append(dict(subset=subset,net_correct_gain=gain,probability=p,diagnostic_only=True))
wc('adoption_matched_random_reference.csv',randomrows);wc('exact_random_net_gain_distribution.csv',distributions)

for p,v in READS.items():assert h(p)==v,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=v,SHA256_after=h(p),unchanged=True) for p,v in READS.items()])
wj('execution_log.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-T,
    executed_command='D:/python/python.exe <new independent directory>/audit_switches.py',read_files=[str(p) for p in READS],
    operations=['verify saved source checksums','label-free fixed masks','four saved-output arithmetic combinations','old endpoint exact metric reproduction',
                'independent tied AP / pairwise AUC / confusion verification','exact adoption-count-matched random subset arithmetic'],
    model_forward=0,autograd=0,optimizers=0,training_updates=0,new_thresholds=0,new_random_seeds=0,
    DEV79=False,Test=False,GPU=False,no_candidate_selected=True,no_deployment=True,no_auto_followup=True))
wj('review_receipt.json',dict(state='PASS_FIXED_FOUR_GROUP_ARITHMETIC_REVIEW',
    prior_SHA256_verified=True,IDs_labels_exact=True,original_A_D_metrics_exact=True,
    B_classes_equal_D=True,C_classes_equal_A=True,masks_label_free=True,
    independent_metrics_max_error=max_metric_error,all_class_metrics_confusions_checked=True,
    random_distribution_sums_to_one=True,random_expectation_matches_closed_form=True,
    original_files_unchanged=True,independent_generalization=False,
    diagnostic_groups_not_promoted_to_candidate=True))
print(json.dumps({'counts':groupcounts,'metrics':[{k:r[k] for k in ['subset','condition','mAP','mAUC','correct_count','corrected_vs_anchor','new_errors_vs_anchor']} for r in overview],
    'random_reference':randomrows,'independent_error':max_metric_error},ensure_ascii=True,indent=2))
