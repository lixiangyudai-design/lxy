"""Retrospective score-line geometry, exact rational arithmetic, no fitted route."""
from pathlib import Path
from fractions import Fraction as Q
import numpy as np,json,csv,hashlib
P=Path(__file__).resolve().parent;R=P.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with np.load(R/'trust4conflict_referral_learnability_control_20261114/predictions_TRAIN_SOURCE_ONLY.npz',allow_pickle=False) as z:
    ids=z['ids'];y=z['labels'];scores=z['branch_scores'];fit=z['fit_indices'];hold=z['holdout_indices']
with np.load(P/'four_condition_logits_TRAIN_SOURCE_ONLY.npz',allow_pickle=False) as z:
    assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],y)
    predictions={n:z[n].argmax(1) for n in ['PRIOR_ONLY','CFP_ONLY_ANCHORED','OCT_ONLY_ANCHORED','BOTH_ANCHORED']}
rows=[];summary=[]
for sn,ix in [('fit488',fit),('internal_development122',hold)]:
    reachable=[]
    for i in ix:
        lo,hi=Q(0),Q(1);lo_open=hi_open=False;impossible=False
        F=[Q(float(v)) for v in scores[i,0]];O=[Q(float(v)) for v in scores[i,1]];c=int(y[i])
        for k in range(4):
            if k==c:continue
            a=F[c]-F[k]-O[c]+O[k];b=O[c]-O[k];strict=c>k
            if a==0:
                if b<0 or b==0 and strict:impossible=True
            elif a>0:
                bound=-b/a
                if bound>lo:lo=bound;lo_open=strict
                elif bound==lo:lo_open=lo_open or strict
            else:
                bound=-b/a
                if bound<hi:hi=bound;hi_open=strict
                elif bound==hi:hi_open=hi_open or strict
        feasible=not impossible and (lo<hi or lo==hi and not(lo_open or hi_open))
        reachable.append(feasible)
        rows.append(dict(split=sn,record_id=str(ids[i]),true_class=c,original_prediction=int(predictions['PRIOR_ONLY'][i]),CFP_prediction=int(scores[i,0].argmax()),OCT_prediction=int(scores[i,1].argmax()),original_correct=bool(predictions['PRIOR_ONLY'][i]==c),any_nonnegative_route_reachable=feasible,CFP_weight_lower=float(lo) if feasible else None,lower_open=lo_open if feasible else None,CFP_weight_upper=float(hi) if feasible else None,upper_open=hi_open if feasible else None,exact_interval=(('(' if lo_open else '[')+str(lo)+','+str(hi)+(')' if hi_open else ']')) if feasible else 'EMPTY',interpretation='Label-informed diagnostic only; not a deployable weight or achieved correction'))
    correct=predictions['PRIOR_ONLY'][ix]==y[ix];reach=np.array(reachable)
    subset=[r for r in rows if r['split']==sn and not r['original_correct']]
    summary.append(dict(split=sn,N=len(ix),current_errors=int((~correct).sum()),errors_reachable_by_some_score_weight=int((~correct&reach).sum()),errors_unreachable_by_any_score_weight=int((~correct&~reach).sum()),reachable_errors_with_both_branch_argmax_wrong=sum(r['CFP_prediction']!=r['true_class'] and r['OCT_prediction']!=r['true_class'] for r in subset if r['any_nonnegative_route_reachable']),scope='Ideal-real score-line feasibility only, not learned or independently evaluated'))
with (P/'route_reachability_per_record.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (P/'route_feasibility_summary.json').open('x',encoding='utf-8') as f:json.dump(dict(summary=summary,method='Exact Fraction intersection, no scan, no epsilon',source_SHA256={str(R/'trust4conflict_referral_learnability_control_20261114/predictions_TRAIN_SOURCE_ONLY.npz'):sha(R/'trust4conflict_referral_learnability_control_20261114/predictions_TRAIN_SOURCE_ONLY.npz'),str(P/'four_condition_logits_TRAIN_SOURCE_ONLY.npz'):sha(P/'four_condition_logits_TRAIN_SOURCE_ONLY.npz')},parameter_updates=0,model_forward=0,no_weights_selected=True),f,indent=2)
print(json.dumps(summary,indent=2))
