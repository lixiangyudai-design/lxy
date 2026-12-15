"""Fit-only scalar arithmetic and source audit; no torch, model or fitting."""
from pathlib import Path
from fractions import Fraction as Q
import csv,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;READS={};OUT=P/'verified_outputs';OUT.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8'))
def arr(p,keys):
    READS[str(p)]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in keys}
def save(n,v):
    with (OUT/n).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def table(n,rows):
    with (OUT/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
read(P/'protocol.json');old=R/'trust4conflict_anchor_branch_contribution_20261114';receipt=read(old/'execution_receipt.json')
npz=Path(next(k for k in receipt['inputs_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')));assert sha(npz)==receipt['inputs_SHA256'][str(npz)]
d=arr(npz,['ids','labels','steps','CFP','corrected','route','prediction']);assert d['steps'][0]==0
sp=read(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.array(sp['fit_indices'])
assert len(fit)==488 and d['ids'][fit].tolist()==sp['fit_ids']
score=np.stack([d['CFP'][0],d['corrected'][0]],1);route=d['route'][0];base=d['prediction'][0]
assert np.array_equal((score*route[:,:,None]).sum(1),base)
reachfile=old/'route_reachability_per_record.csv';READS[str(reachfile)]=sha(reachfile)
reach={}
with reachfile.open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['split']!='fit488':break
        reach[r['record_id']]=r
assert len(reach)==488
rows=[];classnames=['no_amd','dry_amd','pcv','wet_amd']
for i in fit:
    y=int(d['labels'][i]);rp=reach[str(d['ids'][i])];correct=int(base[i].argmax())==y;feasible=rp['any_nonnegative_route_reachable']=='True'
    S=float(route[i].astype(float).sum());w0=float(route[i,0])/S
    lo=float(rp['CFP_weight_lower']) if feasible else None;hi=float(rp['CFP_weight_upper']) if feasible else None
    if correct:action='KEEP_OR_SAFE_INTERVAL'
    elif not feasible:action='NO_SCALAR_ROUTE_SOLUTION'
    elif w0<lo:action='INCREASE_CFP'
    elif w0>hi:action='INCREASE_OCT'
    else:raise AssertionError('Wrong cache label but original weight inside ideal safe interval; investigate rounding')
    prob=np.exp(base[i].astype(float)-base[i].max());prob/=prob.sum();diff=score[i,0].astype(float)-score[i,1].astype(float)
    ce_w=S*(prob@diff-diff[y]);sensitivity=w0*(1-w0);ce_logodds=ce_w*sensitivity
    desirable=bool(-ce_w>0) if action=='INCREASE_CFP' else bool(-ce_w<0) if action=='INCREASE_OCT' else None
    rows.append(dict(record_id=str(d['ids'][i]),true_class=classnames[y],original_prediction=int(base[i].argmax()),CFP_prediction=int(score[i,0].argmax()),OCT_prediction=int(score[i,1].argmax()),action_label=action,CFP_weight=w0,safe_CFP_lower=lo,safe_CFP_upper=hi,route_logodds_weight_sensitivity=sensitivity,relative_to_balanced_sensitivity=4*sensitivity,analytic_CE_dloss_dCFPweight=ce_w,analytic_CE_dloss_dlogodds_residual=ce_logodds,local_CE_direction_toward_feasible_interval=desirable,label_for_training_or_diagnosis_only=True))
coverage=[]
for c in classnames:
    rr=[r for r in rows if r['true_class']==c]
    coverage.append(dict(true_class=c,N=len(rr),KEEP_OR_SAFE_INTERVAL=sum(r['action_label']=='KEEP_OR_SAFE_INTERVAL' for r in rr),INCREASE_CFP=sum(r['action_label']=='INCREASE_CFP' for r in rr),INCREASE_OCT=sum(r['action_label']=='INCREASE_OCT' for r in rr),NO_SCALAR_ROUTE_SOLUTION=sum(r['action_label']=='NO_SCALAR_ROUTE_SOLUTION' for r in rr)))
summary={a:sum(r['action_label']==a for r in rows) for a in ['KEEP_OR_SAFE_INTERVAL','INCREASE_CFP','INCREASE_OCT','NO_SCALAR_ROUTE_SOLUTION']}
repair=[r for r in rows if r['action_label'] in ['INCREASE_CFP','INCREASE_OCT']]
table('fit488_action_and_sensitivity.csv',rows);table('fit_class_action_coverage.csv',coverage)
save('summary.json',dict(actions=summary,coverage=coverage,repairable_records=len(repair),repairable_local_CE_direction_agrees=sum(r['local_CE_direction_toward_feasible_interval'] is True for r in repair),repairable_CFP_weight_range=[min(r['CFP_weight'] for r in repair),max(r['CFP_weight'] for r in repair)],repairable_logodds_sensitivity_range=[min(r['route_logodds_weight_sensitivity'] for r in repair),max(r['route_logodds_weight_sensitivity'] for r in repair)],interpretation='Hypothetical fusedCE route Jacobian, not the prior correctnessMSE training gradient'))
assert all(sha(Path(k))==h for k,h in READS.items())
save('execution_receipt.json',dict(state='FIT_ONLY_STATIC_AUDIT_COMPLETE',source_SHA256=READS,processed_fit_records=488,internal122_used_for_selection=False,weights_fitted_or_selected=False,model_forward=0,autograd=0,parameter_updates=0,DEV79=False,Test=False,next='STOP_NO_NEW_ROUTER_IMPLEMENTED'))
print(json.dumps(dict(actions=summary,coverage=coverage,repairable_CE_direction_agrees=sum(r['local_CE_direction_toward_feasible_interval'] is True for r in repair),N_repairable=len(repair)),indent=2))
