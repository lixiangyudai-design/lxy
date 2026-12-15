"""Fit-only LP existence certificates. Never install or evaluate a new model."""
from pathlib import Path
from fractions import Fraction
import csv,hashlib,json,time
from datetime import datetime,timezone
import numpy as np
import scipy
from scipy.optimize import linprog

O=Path(__file__).resolve().parent;B=O.parent;P=B/'route_l2d_candidate_conditioned_screen_20261115'
T=time.perf_counter();READS={};LP_CALLS=0
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p)
    if p not in READS:READS[p]=h(p)
    return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr,n
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def frac(x):return Fraction.from_float(float(x))
def exact_matrix(a):return [[frac(v) for v in row] for row in a]
def dot(a,b):return sum((x*y for x,y in zip(a,b)),Fraction(0))
def solve_exact_equalities(A,b,seed):
    """RREF exact active equalities, keeping LP free coordinates fixed to its seed."""
    m=len(A);n=len(seed)
    rows=[list(A[i])+[b[i]] for i in range(m)]
    pivot=[];r=0
    for col in range(n):
        pr=next((i for i in range(r,m) if rows[i][col]),None)
        if pr is None:continue
        rows[r],rows[pr]=rows[pr],rows[r]
        q=rows[r][col];rows[r]=[v/q for v in rows[r]]
        for i in range(m):
            if i!=r and rows[i][col]:
                q=rows[i][col];rows[i]=[a-q*b for a,b in zip(rows[i],rows[r])]
        pivot.append(col);r+=1
        if r==m:break
    for row in rows:
        if not any(row[:n]) and row[-1]:return None
    out=[frac(v) for v in seed];free=[i for i in range(n) if i not in pivot]
    for i,col in enumerate(pivot):out[col]=rows[i][-1]-sum((rows[i][j]*out[j] for j in free),Fraction(0))
    return out

pin={}
for line in reg(P/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    sh,p=line.split('  ',1);pin[str(Path(p).resolve())]=sh
def checked(p):
    p=reg(p);assert h(p)==pin[str(p.resolve())],p;return p
c=rj(checked(P/'execution_protocol.json'));src=c['sources'];done=rj(checked(P/'run/completed.json'))
assert done['actual_updates']==400
protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    scope='Three nested logic conditions on existing fit data, not hyperparameter search or model training',
    representation='Unchanged prepared8D candidate-conditioned inputs plus bias',
    conditions={
        'A_MONOTONE_ALL26_STRICT_FIVE':'Direction d: gain_i*[x_i,1] dot d>=0 for all26, >=1 for all5 missing protected cases',
        'B_DECISION_PROTECT_AND_REPAIR':'Existence of affine scores correct on every R2-current-correct or old-protected fit record; ties/both-right impose no condition; required positive/negative choices have signed margin>=1',
        'C_ALL26_PREFERENCES':'Stronger condition: signed margin>=1 on all26 action preferences'},
    unit_margin='Scale convention for strict feasibility, not an inference threshold. With free bias, finite strict-positive/adopt and nonpositive/reject feasibility can be made strict then rescaled.',
    solver=dict(method='HiGHS',primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,coordinate_bounds='unbounded'),
    verification='Exact Fraction arithmetic on stored FP32 feature coefficients: feasible rational witness or Farkas nonnegative dual certificate',
    exact_reconstruction='Use solver active equality rows within fixed1e-7 only for exact certificate reconstruction; no data/feature/decision tolerance relaxation',
    bounds='No arbitrary direction-norm bound, no learning rate, no threshold fitting',
    no_internal122_input=True,no_internal116_retention_claim=True,no_AP_AUC_guarantee=True,
    no_parameter_update=True,no_model_forward=True,no_optimizer=True,no_GPU=True,no_DEV79=True,no_Test=True,no_auto_followup=True)
wj('protocol.json',protocol)
v=load(checked(src['prepared_views']));t=load(checked(src['prepared_training']));z=load(checked(P/'run/fit488_predictions.npz'))
protected=rc(checked(src['protected_IDs']));gates=rj(checked(P/'run/protection_gates.json'))
fit=v['fit_indices'];assert len(fit)==488 and np.array_equal(v['record_ids'][fit],z['record_ids'])
assert set(t['R1_record_ids']).issubset(set(z['record_ids']))
X=t['R1_inputs'].astype(float);gain=t['R1_gains'].astype(int);ids=t['R1_record_ids'];xb=np.column_stack((X,np.ones(26)));S=gain[:,None]*xb
assert X.shape==(26,8) and len(set(ids))==26 and set(gain)=={-1,1}
lookup={str(r):i for i,r in enumerate(z['record_ids'])};preflookup={str(r):i for i,r in enumerate(ids)}
failed=[q['records'] for q in gates['fit488']['R2']['violations'] if q['kind']=='LOST_PROTECTED_CORRECT_RECORDS'][0]
assert len(failed)==5 and set(failed).issubset(set(ids))
oldprotected={r['record_id'] for r in protected if r['subset']=='fit488'};assert len(oldprotected)==454
y=z['labels'];a=z['anchor_logits'].argmax(1);p=z['candidate_logits'].argmax(1);current=z['R2_logits'].argmax(1)
goodA=a==y;goodP=p==y;goodR=current==y
require=np.array([bool(goodR[i] or str(rid) in oldprotected) for i,rid in enumerate(z['record_ids'])])
structural=np.flatnonzero(require&~goodA&~goodP)
assert len(structural)==0,'Required record cannot be repaired by either fixed action'
required_ids={str(z['record_ids'][i]) for i in np.flatnonzero(require&(goodA!=goodP))}
required=np.array([str(r) in required_ids for r in ids])
assert required.sum()==22 and (required&(gain==1)).sum()==8 and (required&(gain==-1)).sum()==14
assert require.sum()==459 and goodR.sum()==454
failedmask=np.array([str(r) in set(failed) for r in ids]);assert failedmask.sum()==5
bA=failedmask.astype(float)
conditions=[('A_MONOTONE_ALL26_STRICT_FIVE',S,bA,ids,gain,'DIRECTION'),
            ('B_DECISION_PROTECT_AND_REPAIR',S[required],np.ones(required.sum()),ids[required],gain[required],'AFFINE_EXISTENCE'),
            ('C_ALL26_PREFERENCES',S,np.ones(26),ids,gain,'AFFINE_EXISTENCE')]
opts={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
summaries=[];constraint_rows=[];dual_rows=[];witnesses={}
for name,A,b,rowids,rowg,kind in conditions:
    LP_CALLS+=1
    res=linprog(np.zeros(9),A_ub=-A,b_ub=-b,bounds=[(None,None)]*9,method='highs',options=opts)
    Aq=exact_matrix(A);bq=[frac(x) for x in b]
    item=dict(condition=name,kind=kind,rows=len(A),variables=9,solver_status=int(res.status),solver_message=res.message,
        classification='UNRESOLVED',exact_certificate=False)
    if res.success:
        q=[frac(v) for v in res.x]
        if kind=='AFFINE_EXISTENCE':
            margins=[dot(row,q) for row in Aq]
            if min(margins)>0:
                minimum=min(margins);q=[v/minimum for v in q]
        values=[dot(row,q)-rhs for row,rhs in zip(Aq,bq)]
        if min(values)<0:
            active=np.flatnonzero(np.abs(A@res.x-b)<=1e-7)
            candidate=solve_exact_equalities([Aq[i] for i in active],[bq[i] for i in active],res.x)
            if candidate is not None and min(dot(row,candidate)-rhs for row,rhs in zip(Aq,bq))>=0:q=candidate
        values=[dot(row,q)-rhs for row,rhs in zip(Aq,bq)]
        if min(values)>=0:
            item.update(classification='EXACT_FEASIBLE',exact_certificate=True,
                min_exact_constraint_slack=str(min(values)),witness_max_abs=float(max(abs(v) for v in q)))
            witnesses[name]=[str(v) for v in q]
        else:item.update(classification='NUMERICAL_FEASIBLE_EXACT_UNRESOLVED',min_exact_constraint_slack=str(min(values)))
        for i,(rid,g) in enumerate(zip(rowids,rowg)):
            constraint_rows.append(dict(condition=name,record_id=str(rid),gain=int(g),rhs=float(b[i]),
                solver_lhs=float(A[i]@res.x),exact_lhs=str(dot(Aq[i],q)),exact_slack=str(values[i]),
                exact_satisfied=values[i]>=0))
    elif res.status==2:
        # Farkas: lambda>=0, A.T lambda=0, b.T lambda=1 -> no Ax>=b.
        LP_CALLS+=1
        E=np.vstack((A.T,b));rhs=np.r_[np.zeros(9),1.]
        dr=linprog(np.ones(len(A)),A_eq=E,b_eq=rhs,bounds=[(0,None)]*len(A),method='highs',options=opts)
        item['dual_solver_status']=int(dr.status)
        if dr.success:
            support=np.flatnonzero(dr.x>0)
            Eq=exact_matrix(E[:,support]);rhsq=[frac(x) for x in rhs]
            active=solve_exact_equalities(Eq,rhsq,dr.x[support])
            if active is not None:
                lam=[Fraction(0) for _ in range(len(A))]
                for i,value in zip(support,active):lam[i]=value
                left=[sum((Aq[i][j]*lam[i] for i in range(len(A))),Fraction(0)) for j in range(9)]
                br=sum((bq[i]*lam[i] for i in range(len(A))),Fraction(0))
                if min(lam)>=0 and all(v==0 for v in left) and br==1:
                    item.update(classification='EXACT_INFEASIBLE',exact_certificate=True,dual_support=int(sum(v>0 for v in lam)),
                        exact_dual_A_transpose_lambda='all9 exactly0',exact_dual_b_dot_lambda='1')
                    witnesses[name]=[str(v) for v in lam]
                    for i,value in enumerate(lam):
                        if value:dual_rows.append(dict(condition=name,record_id=str(rowids[i]),gain=int(rowg[i]),rhs=float(b[i]),lambda_exact=str(value),lambda_float=float(value)))
        if item['classification']=='UNRESOLVED':item['classification']='NUMERICAL_INFEASIBLE_EXACT_UNRESOLVED'
    summaries.append(item)
    wj(name+'_certificate.json',dict(summary=item,variable_role='mathematical existence/certificate only, NOT model parameters to deploy',
        exact_values=witnesses.get(name),no_parameter_update=True,no_validation_evaluation=True))

by={q['condition']:q['classification'] for q in summaries}
if by['A_MONOTONE_ALL26_STRICT_FIVE']=='EXACT_FEASIBLE':assert by['B_DECISION_PROTECT_AND_REPAIR']!='EXACT_INFEASIBLE'
if by['C_ALL26_PREFERENCES']=='EXACT_FEASIBLE':
    assert by['A_MONOTONE_ALL26_STRICT_FIVE']!='EXACT_INFEASIBLE'
    assert by['B_DECISION_PROTECT_AND_REPAIR']!='EXACT_INFEASIBLE'
wc('feasibility_summary.csv',[dict(condition=q['condition'],kind=q['kind'],constraints=q['rows'],variables=q['variables'],solver_status=q['solver_status'],classification=q['classification'],exact_certificate=q['exact_certificate']) for q in summaries])
if constraint_rows:wc('primal_constraint_checks.csv',constraint_rows)
if dual_rows:wc('farkas_dual_support.csv',dual_rows)
wj('feasibility_details.json',dict(conditions=summaries,
    required_fit_records=int(require.sum()),old_protected=454,R2_current_correct=454,
    required_action_choices=22,required_adopt=8,required_keep=14,
    existing_R2_corrections=int((~goodA&goodR).sum()),missing_protected_cases=failed,
    structural_unrepairable_required_records=0,
    applied_directions=0,new_model_parameters_installed=0,new_validation_metrics=0,
    classification_feasibility_does_not_imply_AP_AUC_or_internal_protection=True))
for p,v in READS.items():assert h(p)==v,p
wc('source_manifest.csv',[dict(path=str(p),SHA256_before=v,SHA256_after=h(p),unchanged=True) for p,v in READS.items()])
wj('execution_log.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-T,
    command='D:/python/python.exe <new directory>/audit_feasible_directions.py',read_files=[str(p) for p in READS],
    scipy_version=scipy.__version__,LP_feasibility_calls=LP_CALLS,exact_fraction_verification=True,
    model_training_runs=0,optimizer_instances=0,parameter_updates=0,model_forward=0,autograd=0,
    internal122_arrays_used=False,DEV79=False,Test=False,GPU=False,
    witness_not_installed=True,no_auto_followup=True))
print(json.dumps({'conditions':summaries,'required_action_choices':int(required.sum()),'required_records':int(require.sum()),'lp_calls':LP_CALLS},ensure_ascii=True,indent=2))
