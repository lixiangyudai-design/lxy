"""Frozen-score scalar boundary arithmetic only. No torch or model import."""
from pathlib import Path
from fractions import Fraction as F
import csv,json,hashlib,time,math,traceback
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
D=R/'route_correction_protection_direction_feasibility_20261114'
Z=R/'route_correction_protection_zero_update_20261114'
READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def finite(x):return float(x) if math.isfinite(x) else None
def class_interval(f,o,y):
    lo=F(0);hi=F(1);lc=hc=True;valid=True
    for k in range(4):
        if k==y:continue
        A=F(float(o[y]))-F(float(o[k]));B=F(float(f[y]))-F(float(f[k]))-A
        closed=k>y
        if not B:
            if A<0 or (A==0 and not closed):valid=False
            continue
        root=-A/B
        if B>0:
            if root>lo:lo=root;lc=closed
            elif root==lo:lc=lc and closed
        else:
            if root<hi:hi=root;hc=closed
            elif root==hi:hc=hc and closed
    valid=valid and (lo<hi or (lo==hi and lc and hc))
    return lo,hi,lc,hc,valid
def contains(I,w):
    lo,hi,lc,hc,valid=I
    return valid and (w>lo or (w==lo and lc)) and (w<hi or (w==hi and hc))
def rational_logit(w):
    if w<=0:return -math.inf
    if w>=1:return math.inf
    q=w/(1-w);return math.log(q.numerator)-math.log(q.denominator)
def ray_interval(I,gf,go,a):
    lo,hi,lc,hc,valid=I
    if not valid:return (0.,0.,False,False,False)
    w0=F(float(gf))/(F(float(gf))+F(float(go)))
    if a==0:return (0.,math.inf,True,False,True) if contains(I,w0) else (0.,0.,False,False,False)
    q=math.log(float(gf))-math.log(float(go))
    lower=(rational_logit(lo)-q)/a; upper=(rational_logit(hi)-q)/a
    if a<0:lower,upper,lc,hc=upper,lower,hc,lc
    if lower<0:lower=0.;lc=True
    valid=upper>lower or (upper==lower and lc and hc)
    return lower,upper,lc,hc,valid
def intersects_safe(I,end,end_closed):
    lo,hi,lc,hc,valid=I
    if not valid:return 'NONE'
    L=max(lo,0.);U=min(hi,end)
    if L<U:return 'POSITIVE_WIDTH'
    if L>U or not math.isfinite(L):return 'NONE'
    left=(L>lo or lc) and L>0
    right=(U<hi or hc) and (U<end or end_closed)
    return 'BOUNDARY_ONLY' if left and right else 'NONE'

def main():
    protocol=js(P/'protocol.json');prior=js(D/'execution_receipt.json');review=js(D/'independent_review_receipt.json')
    assert prior['state']=='COMPLETE_TANGENT_FEASIBILITY_ONLY' and review['state']=='PASS_INDEPENDENT_VECTOR_CERTIFICATE_CHECK'
    for path,h in prior['source_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    split=js(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.asarray(split['fit_indices'])
    cache=Path(next(k for k in prior['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')))
    with np.load(mark(cache),allow_pickle=False) as z:
        assert z['steps'][0]==0
        ids=z['ids'][fit].copy();y=z['labels'][fit].copy();f=z['CFP'][0,fit].astype(np.float64);o=z['corrected'][0,fit].astype(np.float64);g=z['route'][0,fit].astype(np.float64);base=z['prediction'][0,fit].copy()
    with np.load(mark(D/'initialization_jacobians_NOT_WEIGHTS.npz'),allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
        H=z['hidden_features'].copy();actions=z['actions'].copy();names=z['case_names'].tolist();vectors=z['case_direction_vectors'].copy()
    with np.load(mark(Z/'zero_update_gradients_NOT_WEIGHTS.npz'),allow_pickle=False) as z:ordinary=-z['correction_gradient'][88:].copy()
    assert ids.tolist()==split['fit_ids']
    protect=base.argmax(1)==y;wrong=~protect
    assert (protect.sum(),wrong.sum())==(449,39)
    rawI=[class_interval(f[i],o[i],int(y[i])) for i in range(len(ids))]
    rational_pred=[]
    for i in range(len(ids)):
        gf=F(float(g[i,0]));go=F(float(g[i,1]));scores=[gf*F(float(f[i,k]))+go*F(float(o[i,k])) for k in range(4)]
        rational_pred.append(max(range(4),key=lambda k:scores[k]))
        w0=gf/(gf+go)
        assert contains(rawI[i],w0)==bool(protect[i])
    assert np.array_equal(rational_pred,base.argmax(1)), 'Rational versus cached baseline argmax mismatch'
    assert sum(rawI[i][-1] for i in np.where(wrong)[0])==28
    primary='NONE__EVERY_CORRECTION_RECORD_NONINCREASING_CE'
    mean='NONE__GROUP_MEANS_ONLY'
    rays=[('PRIMARY_INDIVIDUAL_SAFE_CE_DIRECTION',vectors[names.index(primary)]),('REFERENCE_ORDINARY_NEGATIVE_GRADIENT',ordinary),('REFERENCE_ACTION_GROUP_MEAN_DIRECTION',vectors[names.index(mean)])]
    detail=[]; summaries=[];eventrows=[];delta_all=[]
    for name,d in rays:
        a=H@d;delta_all.append(a)
        intervals=[ray_interval(rawI[i],g[i,0],g[i,1],float(a[i])) for i in range(len(ids))]
        assert all(I[-1] and I[0]==0 and I[2] for i,I in enumerate(intervals) if protect[i])
        end=min(intervals[i][1] for i in np.where(protect)[0])
        first_harm=[i for i in np.where(protect)[0] if intervals[i][1]==end] if math.isfinite(end) else []
        end_closed=all(intervals[i][3] for i in first_harm) if first_harm else False
        entries=[intervals[i][0] for i in np.where(wrong)[0] if intervals[i][-1]]
        first=min(entries) if entries else math.inf
        first_correct=[i for i in np.where(wrong)[0] if intervals[i][-1] and intervals[i][0]==first]
        overlaps=[(i,intersects_safe(intervals[i],end,end_closed)) for i in np.where(wrong)[0]]
        positive=[i for i,k in overlaps if k=='POSITIVE_WIDTH'];boundary=[i for i,k in overlaps if k=='BOUNDARY_ONLY']
        summary=dict(direction=name,primary=name.startswith('PRIMARY'),first_correction_entry_boundary=finite(first),first_protected_exit_boundary=finite(end),common_protection_upper_closed=end_closed,has_positive_width_safe_correction=bool(positive),records_with_individual_correction_interval_overlapping_safe_range=len(positive),boundary_only_records=len(boundary),correction_to_harm_boundary_ratio=finite(first/end) if math.isfinite(first) and end>0 else None,first_correction_records=[str(ids[i]) for i in first_correct],first_harm_records=[str(ids[i]) for i in first_harm],safe_correction_records=[str(ids[i]) for i in positive],warning='Overlap count is not simultaneous correct count; no step chosen, no actual prediction evaluated')
        summaries.append(summary)
        for i,I in enumerate(intervals):
            lo,hi,lc,hc,valid=I; wlo,whi,wlc,whc,wvalid=rawI[i]
            overlap=intersects_safe(I,end,end_closed) if wrong[i] else 'PROTECTED'
            detail.append(dict(direction=name,record_id=str(ids[i]),true_class=int(y[i]),original_prediction=int(base[i].argmax()),action=str(actions[i]),original_correct=bool(protect[i]),delta_per_unit_direction=float(a[i]),true_class_weight_interval_valid=wvalid,weight_lower_rational=str(wlo),weight_upper_rational=str(whi),weight_lower_closed=wlc,weight_upper_closed=whc,true_class_ray_interval_valid=valid,t_lower=finite(lo) if valid else None,t_upper=finite(hi) if valid else None,t_upper_unbounded=valid and math.isinf(hi),t_lower_closed=lc if valid else None,t_upper_closed=hc if valid else None,safe_overlap=overlap,note='Analytic continuous interval only, not a model update or chosen step'))
            if valid:
                if math.isfinite(lo) and lo>0:eventrows.append(dict(direction=name,event='TRUE_CLASS_ENTRY',t=lo,endpoint_closed=lc,record_id=str(ids[i]),true_class=int(y[i]),original_correct=bool(protect[i])))
                if math.isfinite(hi):eventrows.append(dict(direction=name,event='TRUE_CLASS_EXIT',t=hi,endpoint_closed=hc,record_id=str(ids[i]),true_class=int(y[i]),original_correct=bool(protect[i])))
    table('per_record_exact_class_intervals.csv',detail)
    table('fixed_direction_boundary_comparison.csv',[{k:v for k,v in s.items() if not isinstance(v,list)} for s in summaries])
    table('analytic_boundary_events.csv',sorted(eventrows,key=lambda x:(x['direction'],x['t'],x['record_id'])))
    with (P/'fixed_ray_derivatives_NOT_WEIGHTS.npz').open('xb') as q:np.savez_compressed(q,record_ids=ids,labels=y,delta_per_unit_t=np.stack(delta_all),direction_names=np.asarray([n for n,d in rays]))
    assert all(sha(Path(k))==v for k,v in READS.items())
    save('execution_receipt.json',dict(state='COMPLETE_FIXED_RAY_BOUNDARY_AUDIT',source_SHA256=READS,record_count=488,protected_count=449,wrong_count=39,route_reachable_wrong_count=28,baseline_rational_argmax_matches_cached=True,directions=summaries,model_forward_calls=0,backward_calls=0,parameter_updates=0,optimizer_instances=0,step_grid=False,step_selected=False,new_direction_optimization=False,DEV79=False,Test=False,internal122=False,precision='Exact rational score intervals plus Float64 logarithmic t boundaries; not BF16 execution',elapsed_seconds=time.monotonic()-START))
    print(json.dumps(summaries,ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),parameter_updates=0,auto_retry=False));raise
