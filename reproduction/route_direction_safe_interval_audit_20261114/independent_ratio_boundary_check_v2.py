"""Independent positive-ratio half-line inequalities; no network or parameter fit."""
from pathlib import Path
from fractions import Fraction as F
import csv,json,math,hashlib,time
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;READS={};T=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def readcsv(p):
    with mark(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rec=js(P/'execution_receipt.json');rows=readcsv(P/'per_record_exact_class_intervals.csv')
for path,h in rec['source_SHA256'].items():assert sha(Path(path))==h
split=js(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.asarray(split['fit_indices'])
cache=Path(next(k for k in rec['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')))
with np.load(mark(cache),allow_pickle=False) as z:
    ids=z['ids'][fit];y=z['labels'][fit];f=z['CFP'][0,fit].astype(np.float64);o=z['corrected'][0,fit].astype(np.float64);g=z['route'][0,fit].astype(np.float64);base=z['prediction'][0,fit]
with np.load(mark(P/'fixed_ray_derivatives_NOT_WEIGHTS.npz'),allow_pickle=False) as z:
    assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
    names=z['direction_names'].tolist();delta=z['delta_per_unit_t'].copy()
assert ids.tolist()==split['fit_ids'];keep=base.argmax(1)==y

def ratio_interval(i,a):
    lower=F(0);upper=None;lc=False;uc=False;valid=True
    for k in range(4):
        if k==y[i]:continue
        A=F(float(f[i,y[i]]))-F(float(f[i,k]));B=F(float(o[i,y[i]]))-F(float(o[i,k]))
        closed=k>y[i]
        if A==0:
            if B<0 or (B==0 and not closed):valid=False
        elif A>0:
            root=-B/A
            if root>lower:lower=root;lc=closed
            elif root==lower:lc=lc and closed
        else:
            root=-B/A
            if upper is None or root<upper:upper=root;uc=closed
            elif root==upper:uc=uc and closed
    if upper is not None:valid=valid and (lower<upper or (lower==upper and lc and uc))
    if not valid:return (0.,0.,False,False,False)
    r0=F(float(g[i,0]))/F(float(g[i,1]))
    if a==0:
        inside=(r0>lower or (r0==lower and lc)) and (upper is None or r0<upper or (r0==upper and uc))
        return (0.,math.inf,True,False,True) if inside else (0.,0.,False,False,False)
    def logfrac(q):return math.log(q.numerator)-math.log(q.denominator)
    log0=logfrac(r0)
    lo=(-math.inf if lower==0 else logfrac(lower))-log0
    hi=(math.inf if upper is None else logfrac(upper))-log0
    lo/=a;hi/=a
    if a<0:lo,hi,lc,uc=hi,lo,uc,lc
    if lo<0:lo=0.;lc=True
    return (lo,hi,lc,uc,hi>lo or (hi==lo and lc and uc))

max_error=0.;checked=0;boundary_rows=[];summary=[]
for j,name in enumerate(names):
    sub=rows[j*488:(j+1)*488]
    assert [r['record_id'] for r in sub]==ids.tolist() and all(r['direction']==name for r in sub)
    Is=[]
    for i,r in enumerate(sub):
        I=ratio_interval(i,float(delta[j,i]));Is.append(I);lo,hi,lc,hc,valid=I
        assert valid==(r['true_class_ray_interval_valid']=='True')
        if not valid:continue
        assert lc==(r['t_lower_closed']=='True')
        if math.isfinite(hi):assert hc==(r['t_upper_closed']=='True')
        # Infinity is not a real endpoint; its closure flag has no finite-step meaning.
        assert math.isinf(hi)==(r['t_upper_unbounded']=='True')
        for label,x in [('t_lower',lo),('t_upper',hi)]:
            if not math.isfinite(x):continue
            old=float(r[label]);error=abs(x-old)/max(1.,abs(x));max_error=max(max_error,error)
            assert error<3e-12,(name,i,label,x,old)
        # Evaluate no fitted step: only scalar equality at each finite event.
        for event,t in [('entry',lo),('exit',hi)]:
            if not math.isfinite(t) or t<=0:continue
            original_logratio=math.log(g[i,0])-math.log(g[i,1]);at_logratio=original_logratio+float(delta[j,i])*t
            relative=[]
            for k in range(4):
                if k==y[i]:continue
                A=F(float(f[i,y[i]]))-F(float(f[i,k]));B=F(float(o[i,y[i]]))-F(float(o[i,k]))
                if A and -B/A>0:
                    root=-B/A;relative.append(abs(at_logratio-(math.log(root.numerator)-math.log(root.denominator))))
            assert relative and min(relative)<1e-10
            boundary_rows.append(dict(direction=name,record_id=str(ids[i]),event=event,t=t,logratio_root_residual=min(relative)))
        checked+=1
    end=min(Is[i][1] for i in np.where(keep)[0]);first=min(Is[i][0] for i in np.where(~keep)[0] if Is[i][-1])
    original=rec['directions'][j]
    assert abs(end-original['first_protected_exit_boundary'])<1e-12 and abs(first-original['first_correction_entry_boundary'])<1e-12
    positive=[i for i in np.where(~keep)[0] if Is[i][-1] and max(0.,Is[i][0])<min(end,Is[i][1])]
    assert [str(ids[i]) for i in positive]==original['safe_correction_records']
    perclass={str(k):sum(int(y[i])==k for i in positive) for k in range(4)}
    summary.append(dict(direction=name,first_correction_boundary=first,first_protected_exit_boundary=end,positive_width_overlap_records=len(positive),overlap_record_true_class_counts=perclass,not_simultaneous_correct_count=True))
assert all(sha(Path(k))==h for k,h in READS.items())
with (P/'independent_boundary_root_checks.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(boundary_rows[0]));w.writeheader();w.writerows(boundary_rows)
out=dict(state='PASS_INDEPENDENT_RATIO_HALF_LINE_CHECK',method='Direct inequalities in positive unnormalized route ratio; independent of normalized-weight interval conversion',checked_valid_record_direction_intervals=checked,checked_finite_boundary_roots=len(boundary_rows),max_relative_boundary_difference=max_error,source_SHA256=READS,directions=summary,model_forward_calls=0,parameter_updates=0,step_selected=False,DEV79=False,Test=False,elapsed_seconds=time.monotonic()-T)
with (P/'independent_review_receipt.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({k:v for k,v in out.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))
