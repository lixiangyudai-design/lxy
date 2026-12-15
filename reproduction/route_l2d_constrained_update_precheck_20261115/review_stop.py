"""Independent review of the STOP, not another update attempt."""
from pathlib import Path
from fractions import Fraction as Q
from datetime import datetime, timezone
import csv, hashlib, json, time
import numpy as np
from scipy.optimize import linprog

O=Path(__file__).resolve().parent
B=O.parent
START=time.perf_counter()
READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);v=sha(p)
    if p in READS:assert READS[p]==v
    READS[p]=v;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(name,x):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(name,rows):
    assert rows
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def q(x):return Q.from_float(float(x))
def solve(M,rhs):
    rows=[list(a)+[b] for a,b in zip(M,rhs)];m=len(rows);n=len(rows[0])-1;piv=[];r=0
    for col in range(n):
        k=next((i for i in range(r,m) if rows[i][col]),None)
        if k is None:continue
        rows[r],rows[k]=rows[k],rows[r];d=rows[r][col];rows[r]=[x/d for x in rows[r]]
        for i in range(m):
            if i!=r and rows[i][col]:
                d=rows[i][col];rows[i]=[a-d*b for a,b in zip(rows[i],rows[r])]
        piv.append(col);r+=1
        if r==m:break
    assert all(any(a[:n]) or not a[-1] for a in rows)
    out=[Q(0)]*n
    for i,col in enumerate(piv):out[col]=rows[i][-1]
    return out

protocol=rj(O/'constrained_update_protocol.json')
receipt=rj(O/'precheck_receipt.json')
manifest=rc(O/'source_manifest.csv')
for row in manifest:assert sha(reg(row['path']))==row['SHA256_before']==row['SHA256_after']
assert receipt['applied_updates']==0 and receipt['QP_calls']==0
assert receipt['state']=='STOP_FIXED_BUDGET_OR_FP32_TERMINAL_CHECK_FAILED'
cases=rc(O/'case_constraint_precheck.csv')
assert len(cases)==22 and sum(r['recovery_case']=='True' for r in cases)==5
P=B/'route_l2d_candidate_conditioned_screen_20261115'
src=rj(P/'execution_protocol.json')['sources']
with np.load(reg(src['prepared_training']),allow_pickle=False) as z:
    ids=z['R1_record_ids'].copy();x=z['R1_inputs'].astype(float);g=z['R1_gains'].astype(int)
ix={str(r):i for i,r in enumerate(ids)}
pick=np.array([ix[r['record_id']] for r in cases])
S=g[pick,None]*np.column_stack((x[pick],np.ones(22)))
theta0=np.array([float(r['value']) for r in rc(P/'run/R2_parameters.csv')])
m=protocol['numerical_target']['value']
assert m==min(float(r['R2_signed_margin']) for r in cases if r['recovery_case']=='False')
cap=protocol['proposed_future_budget']['updates']*protocol['proposed_future_budget']['learning_rate']
# Remove the extra floating-point reserve for this review. If this RELAXED system
# is already infeasible, the stopped, stronger system is also infeasible.
# Ax>=b contains22 margin requirements plus18 terminal box faces.
A=np.vstack((S,np.eye(9),-np.eye(9)))
b=np.r_[np.full(22,m),theta0-cap,-theta0-cap]
Eq=np.vstack((A.T,b));rhs=np.r_[np.zeros(9),1.]
dr=linprog(np.ones(40),A_eq=Eq,b_eq=rhs,bounds=[(0,None)]*40,
           method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
assert dr.success,dr.message
support=np.flatnonzero(dr.x>0)
coeff=[[q(v) for v in row] for row in Eq[:,support]]
lam_small=solve(coeff,[q(v) for v in rhs])
lam=[Q(0)]*40
for i,v in zip(support,lam_small):lam[i]=v
assert min(lam)>=0
left=[sum((q(A[i,j])*lam[i] for i in range(40)),Q(0)) for j in range(9)]
right=sum((q(b[i])*lam[i] for i in range(40)),Q(0))
assert all(v==0 for v in left) and right==1
support_rows=[]
for i,v in enumerate(lam):
    if not v:continue
    role='CASE_MIN_MARGIN' if i<22 else ('PARAM_LOWER_BOX' if i<31 else 'PARAM_UPPER_BOX')
    name=cases[i]['record_id'] if i<22 else f'parameter{(i-22)%9}'
    support_rows.append(dict(constraint=i,role=role,record_or_parameter=name,rhs=float(b[i]),dual_lambda_exact=str(v)))
wc('stopped_protocol_exact_dual_support.csv',support_rows)
wj('review_receipt.json',dict(
    state='PASS_REVIEW_OF_STOP_NOT_TRAINING_APPROVAL',
    source_hashes_unchanged=True,
    stronger_margin_target_is_added_design_choice=True,
    inherited_margin_is_not_user_classification_requirement=True,
    terminal_box_and_inherited_margin_exactly_incompatible=True,
    proof='Farkas exact rational certificate: lambda>=0, A.T lambda=0, b.T lambda=1. Even after removing FP32 reserve.',
    exact_dual_support=len(support_rows),
    does_not_disprove_decision_only_protection=True,
    does_not_prove9parameters_insufficient=True,
    first_projected_step='NOT_RUN_DUE_TO_TERMINAL_STOP',
    full_future_trajectory='NOT_RUN',internal116='NOT_TESTED',new_mAP='NOT_COMPUTED',
    new_parameter_updates=0,new_model_checkpoints=0,model_forward=0,optimizer=0,
    internal122_arrays_read=False,DEV79=False,Test=False,
    independent_review_dual_LP_calls=1,review_training_or_protocol_retries=0))
assert all(sha(p)==v for p,v in READS.items())
wc('review_source_manifest.csv',[dict(path=str(p),SHA256_before=v,SHA256_after=sha(p),unchanged=True) for p,v in READS.items()])
wj('review_execution_log.json',dict(command=f'D:/python/python.exe {__file__}',
    completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-START,
    read_files=[str(p) for p in READS],verification_LP_calls=1,training_runs=0,
    parameter_updates=0,unrun_first_step_QP=True,no_followup_attempt=True))
print(json.dumps({'review':'STOP_VERIFIED_EXACTLY','dual_support':len(support_rows),
    'minimum_margin':m,'terminal_coordinate_cap':cap,
    'decision_only_feasibility_not_disproved':True},indent=2))
