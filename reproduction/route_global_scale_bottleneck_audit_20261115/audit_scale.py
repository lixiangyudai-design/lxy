"""Saved-array arithmetic only: no Torch, predictor fitting, threshold or gate search."""
from pathlib import Path
import json,csv,hashlib,math,sys,time,datetime,shutil
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;OLD=R/'route_affine_mechanism_controls_20261114';READS={}
FEATURES=['CFP_confidence','OCT_confidence','CFP_top2_margin','OCT_top2_margin','baseline_top2_margin','CFP_entropy','OCT_entropy','CFP_route_fraction','branch_disagreement','branch_JS','raw_delta','abs_raw_delta']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rows):
    if not rows:return
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
    c=read(OLD/'protocol.json');done=read(OLD/'run/completed.json');verified=read(OLD/'review/independent_review_receipt.json');assert verified['state']=='PASS_FIXED_MECHANISM_REVIEW'
    paths=[OLD/'protocol.json',OLD/'run/completed.json',OLD/'review/independent_review_receipt.json',OLD/'run/ordinary_fit_only_calibration.json',OLD/'run/metrics_full.json',OLD/'review/actual_calibration_tradeoffs.csv',Path(c['sources']['cache']),Path(c['sources']['split']),Path(c['historical_closeout'])/'completion/AFFINE_CONTROL_SEED0/fit_only_calibration.json']
    paths += [OLD/'run'/f'{s}_predictions.npz' for s in ['fit488','internal122']]
    for p,h in done['source_SHA256'].items():assert sha(Path(p))==h,p
    source=OLD/'interval_helpers.py';shutil.copyfile(source,P/'interval_helpers.py');paths.append(source)
    save(P/'protocol.json',dict(fixed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='Read-only saved-output global amplitude bottleneck diagnosis',cache=c['sources']['cache'],split=c['sources']['split'],source_SHA256={str(p):sha(p) for p in paths},scripts_SHA256={'audit_scale.py':sha(Path(__file__)),'interval_helpers.py':sha(P/'interval_helpers.py')},arms=['COMMON','ORDINARY'],primary='COMMON',main_data='fit488',internal_role='Fixed descriptive check only, never fits a predictor',questions=['Which fit original-correct constraints limit global k?','Are lost corrections incompatible with all449 safety, or merely the0.99 buffer?','What inference-visible features overlap between lost corrections and raw newly wrong correct records?'],features=FEATURES,feature_orientation='Higher raw statistic against lost-correction group; never flip AUC to report only favorable values',comparisons='All fixed12 features, median/quartiles/ranges and label-retrospective pairwise AUROC; nearest cross-group pair in exact10 raw input Euclidean and unit-input cosine; no classifier, threshold or feature selection',stopping='Intervals can prove shared-scalar conflict. Finite descriptive separation cannot prove reliable out-of-sample selection. Overlap cannot prove information-theoretic impossibility. Stop without new module.',no_training=True,no_model_forward=True,no_new_metrics_sweep=True,no_Test=True,no_DEV79=True,no_retry=True))
    save(P/'prelaunch_serial_review.json',dict(source='PASS: historical independent receipt, pinned source cache and saved outputs',logic='Label-derived intervals only retrospective; inference features exclude labels and correct-class margins',unproven='No predictor performance, no deployable rule, no novelty or independent generalization conclusion',scope='Only this fixed audit; no subsequent experiment'))
    print('PROTOCOL_FIXED_SAVED_ARRAYS_ONLY')
def softmax(z):
    z=z.astype(np.float64);q=np.exp(z-z.max(1,keepdims=True));return q/q.sum(1,keepdims=True)
def in_interval(k,t):
    a,b,lc,uc,valid=t
    return valid and (k>a or k==a and lc) and (k<b or k==b and uc)
def intersection(a,b):
    lo=max(a[0],b[0]);hi=min(a[1],b[1]);lc=all(t[2] for t in [a,b] if t[0]==lo);uc=all(t[3] for t in [a,b] if t[1]==hi)
    return lo,hi,lc,uc,a[4] and b[4] and (lo<hi or lo==hi and lc and uc)
def interval(f,o,g,y,d):
    from interval_helpers import weight_interval,logit
    d=float(d)
    L,U,lc,uc,v=weight_interval(f,o,y)
    if not v:return 0.,0.,False,False,False
    if d==0:
        w=float(g[0])/(float(g[0])+float(g[1]));valid=(w>float(L) or w==float(L) and lc) and (w<float(U) or w==float(U) and uc)
        return 0.,1.,True,True,valid
    q=math.log(float(g[0]))-math.log(float(g[1]));a=(logit(L)-q)/d;b=(logit(U)-q)/d
    if d<0:a,b,lc,uc=b,a,uc,lc
    if a<0:a=0.;lc=True
    if b>1:b=1.;uc=True
    return a,b,lc,uc,a<b or a==b and lc and uc
def numeric(v):return float(v) if math.isfinite(float(v)) else ('NEG_INF' if v<0 else 'POS_INF')
def analyze():
    start=time.monotonic();c=read(P/'protocol.json')
    for p,h in c['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    for p,h in c['scripts_SHA256'].items():assert sha(P/p)==h,p
    split=read(Path(c['split']));out=P/'results';out.mkdir(exist_ok=False)
    with np.load(mark(Path(c['cache'])),allow_pickle=False) as z:
        assert z['steps'][0]==0
        cache={k:z[k][0].copy() for k in ['CFP','corrected','route','prediction']};allids=z['ids'].copy();ally=z['labels'].copy()
    oldc=read(OLD/'protocol.json');scales={'COMMON':read(Path(oldc['historical_closeout'])/'completion/AFFINE_CONTROL_SEED0/fit_only_calibration.json')['kappa'],'ORDINARY':read(OLD/'run/ordinary_fit_only_calibration.json')['kappa']}
    records=[];visible=[];bounds=[];pairs=[];summaries=[];feature_stats=[];aucs=[];global_intervals={};dataset={};sumdict={}
    for sub,ikey,idkey in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
        idx=np.asarray(split[ikey]);ids=allids[idx];y=ally[idx];f=cache['CFP'][idx];o=cache['corrected'][idx];g=cache['route'][idx];base=cache['prediction'][idx];assert ids.tolist()==split[idkey]
        with np.load(mark(OLD/'run'/f'{sub}_predictions.npz'),allow_pickle=False) as z:arr={k:z[k].copy() for k in z.files}
        assert np.array_equal(arr['record_ids'],ids) and np.array_equal(arr['labels'],y) and np.array_equal(arr['BASELINE_logits'],base)
        pf,po,pb=map(softmax,[f,o,base]);middle=(pf+po)/2
        entropy=lambda p:-(p*np.log(np.clip(p,1e-300,1))).sum(1)/math.log(4)
        margin=lambda p:np.sort(p,axis=1)[:,-1]-np.sort(p,axis=1)[:,-2]
        fixed=dict(CFP_confidence=pf.max(1),OCT_confidence=po.max(1),CFP_top2_margin=margin(pf),OCT_top2_margin=margin(po),baseline_top2_margin=margin(pb),CFP_entropy=entropy(pf),OCT_entropy=entropy(po),CFP_route_fraction=g[:,0].astype(float)/g.sum(1,dtype=np.float64),branch_disagreement=(f.argmax(1)!=o.argmax(1)).astype(float),branch_JS=.5*((pf*np.log(pf/middle)).sum(1)+(po*np.log(po/middle)).sum(1)))
        x=np.concatenate((f-f.mean(1,keepdims=True),o-o.mean(1,keepdims=True),g),1).astype(np.float64)
        for arm in c['arms']:
            d=arr[arm+'_RAW_delta'][:,0].astype(float);raw=arr[arm+'_RAW_logits'].argmax(1);safe=arr[arm+'_SAFE_logits'].argmax(1);bpred=base.argmax(1);keep=bpred==y
            lost=(~keep)&(raw==y)&(safe!=y);retained=(~keep)&(raw==y)&(safe==y);harm=keep&(raw!=y);protected=keep&(raw==y)
            assert np.array_equal(arr[arm+'_SAFE_delta'],arr[arm+'_RAW_delta']*np.float32(scales[arm]))
            ts=[interval(f[i],o[i],g[i],int(y[i]),d[i]) for i in range(len(y))]
            for kval,pred in [(0.,bpred),(scales[arm],safe),(1.,raw)]:assert np.array_equal([in_interval(kval,t) for t in ts],pred==y),(sub,arm,kval)
            if sub=='fit488':
                t=(0.,1.,True,True,True)
                for j in np.where(keep)[0]:t=intersection(t,ts[j])
                assert t[4] and t[0]==0 and t[2]
                expected=1. if t[1]==1 and t[3] else .99*t[1];assert expected==scales[arm]
                global_intervals[arm]=t
                for j in np.where(keep)[0]:bounds.append(dict(arm=arm,record_id=str(ids[j]),label=int(y[j]),safe_k_upper=numeric(ts[j][1]),upper_closed=ts[j][3],binding=ts[j][1]==t[1],raw_prediction=int(raw[j]),raw_delta=d[j]))
            glob=global_intervals[arm];features={**fixed,'raw_delta':d,'abs_raw_delta':np.abs(d)};assert set(features)==set(FEATURES)
            groups={'LOST_CORRECTION':lost,'RETAINED_CORRECTION':retained,'RAW_NEW_ERROR':harm,'PROTECTED_WITHOUT_CALIBRATION':protected}
            incompatible=buffer=0
            for j,rid in enumerate(ids):
                t=ts[j];compatible=intersection(t,glob)[4]
                if lost[j]:incompatible+=int(not compatible);buffer+=int(compatible)
                group=next((n for n,mask in groups.items() if mask[j]),'OTHER')
                blocked=sum(not intersection(t,ts[k])[4] for k in np.where(keep)[0]) if sub=='fit488' and lost[j] else 'NOT_COMPUTED'
                records.append(dict(subset=sub,arm=arm,record_id=str(rid),label=int(y[j]),CFP_prediction=int(f[j].argmax()),OCT_prediction=int(o[j].argmax()),baseline_prediction=int(bpred[j]),raw_prediction=int(raw[j]),safe_prediction=int(safe[j]),group=group,k_lower=numeric(t[0]),k_upper=numeric(t[1]),lower_closed=t[2],upper_closed=t[3],valid_interval=t[4],intersects_full_fit449_safe_interval=compatible,fit_protected_constraints_blocking_target=blocked,raw_delta=d[j],selected_k=scales[arm]))
                visible.append(dict(subset=sub,arm=arm,record_id=str(rid),group=group,**{k:float(features[k][j]) for k in FEATURES}))
            summary=dict(subset=sub,arm=arm,lost_corrections=int(lost.sum()),retained_corrections=int(retained.sum()),raw_new_errors=int(harm.sum()),safe_new_errors=int((keep&(safe!=y)).sum()),lost_incompatible_with_all449_safety=incompatible,lost_still_possible_in_full_safe_interval_but_not_chosen=buffer,fit_global_safe_upper=glob[1],selected_k=scales[arm],binding_fit_ids=[r['record_id'] for r in bounds if r['arm']==arm and r['binding']])
            summaries.append(summary);sumdict[sub+'/'+arm]=summary
            for key in FEATURES:
                for gn,mask in groups.items():
                    v=features[key][mask]
                    if len(v):feature_stats.append(dict(subset=sub,arm=arm,feature=key,group=gn,n=len(v),mean=float(v.mean()),minimum=float(v.min()),q25=float(np.quantile(v,.25)),median=float(np.median(v)),q75=float(np.quantile(v,.75)),maximum=float(v.max())))
                a=features[key][lost];b=features[key][harm]
                if len(a) and len(b):aucs.append(dict(subset=sub,arm=arm,feature=key,n_lost=len(a),n_harm=len(b),unflipped_descriptive_AUC=float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b))),range_overlap=bool(max(a.min(),b.min())<=min(a.max(),b.max())),not_predictor_validation=True))
            # Cross-group pairs use inputs available at inference; labels only define audit groups.
            xnorm=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-300)
            for j in np.where(lost)[0]:
                hi=np.where(harm)[0]
                if not len(hi):continue
                distances=np.linalg.norm(x[hi]-x[j],axis=1);cos=xnorm[hi]@xnorm[j]
                for mode,k in [('RAW_INPUT_EUCLIDEAN',int(hi[np.argmin(distances)])),('UNIT_INPUT_COSINE',int(hi[np.argmax(cos)]))]:
                    pairs.append(dict(subset=sub,arm=arm,mode=mode,lost_record_id=str(ids[j]),harm_record_id=str(ids[k]),lost_label=int(y[j]),harm_label=int(y[k]),raw_input_distance=float(np.linalg.norm(x[k]-x[j])),input_cosine=float(xnorm[k]@xnorm[j]),exact_input_equal=bool(np.array_equal(x[j],x[k])),lost_CFP_prediction=int(f[j].argmax()),lost_OCT_prediction=int(o[j].argmax()),harm_CFP_prediction=int(f[k].argmax()),harm_OCT_prediction=int(o[k].argmax()),lost_CFP_route=float(features['CFP_route_fraction'][j]),harm_CFP_route=float(features['CFP_route_fraction'][k])))
            dataset[sub+'/'+arm]=(features,lost,harm)
    # Keep all feature directions exactly as specified; do not select a favorable feature.
    direction_checks=[]
    for arm in c['arms']:
        for key in FEATURES:
            a=next(r for r in aucs if r['subset']=='fit488' and r['arm']==arm and r['feature']==key);b=next(r for r in aucs if r['subset']=='internal122' and r['arm']==arm and r['feature']==key)
            direction_checks.append(dict(arm=arm,feature=key,fit_descriptive_AUC=a['unflipped_descriptive_AUC'],internal_descriptive_AUC=b['unflipped_descriptive_AUC'],same_side_of_half=(a['unflipped_descriptive_AUC']-.5)*(b['unflipped_descriptive_AUC']-.5)>0,fit_range_overlap=a['range_overlap'],internal_range_overlap=b['range_overlap'],deployment_evidence='INSUFFICIENT_NO_PREDICTOR_FIT_OR_INDEPENDENT_EVALUATION'))
    tab(out/'per_record_k_intervals.csv',records);tab(out/'fit_protection_constraints.csv',sorted(bounds,key=lambda r:(r['arm'],r['safe_k_upper'])));tab(out/'inference_visible_features.csv',visible);tab(out/'feature_group_statistics.csv',feature_stats);tab(out/'all_prespecified_feature_AUCs.csv',aucs);tab(out/'feature_direction_checks.csv',direction_checks);tab(out/'nearest_opposite_outcome_pairs.csv',pairs)
    save(out/'summary.json',dict(per_arm=summaries,all449_global_intervals={a:list(t) for a,t in global_intervals.items()},exact_opposite_outcome_input_duplicates=sum(r['exact_input_equal'] for r in pairs),feature_count=len(FEATURES),no_feature_selected=True,conclusion_global_scale='SUPPORTED_AS_FIXED_DIRECTION_CONSTRAINT_IF_INCOMPATIBLE_RECORDS_EXIST',conclusion_learnable_selectivity='INCONCLUSIVE',novelty='NOT_ESTABLISHED'))
    assert all(sha(Path(p))==h for p,h in READS.items())
    save(out/'execution_receipt.json',dict(state='COMPLETE_SAVED_ARRAY_SCALE_AUDIT',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256=READS,elapsed_seconds=time.monotonic()-start,source_readout_replayed=False,model_forward=0,gradient=0,training_updates=0,predictor_fits=0,selected_thresholds=0,new_k_values_evaluated_for_metrics=0,DEV79=False,Test=False,GPU=False,no_automatic_followup=True))
    print(json.dumps(dict(state='COMPLETE',summaries=summaries,direction_checks=[r for r in direction_checks if r['arm']=='COMMON']),ensure_ascii=False,indent=2))
if __name__=='__main__':prepare() if '--prepare' in sys.argv else analyze()
