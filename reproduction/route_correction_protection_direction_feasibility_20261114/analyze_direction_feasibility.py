"""Initialization tangent LPs only; no network forward, backward or updates."""
from pathlib import Path
import csv, hashlib, json, time, traceback, itertools
import numpy as np
import scipy
from scipy.special import erf, softmax
from scipy.optimize import linprog
import torch
from torch import nn

P=Path(__file__).resolve().parent; R=P.parent
S=R/'route_correction_protection_zero_update_20261114'
START=time.monotonic(); READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def table(p):
    with mark(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,x):
    with (P/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def normalize(a):
    n=np.linalg.norm(a,axis=1);return a[n>0]/n[n>0,None]

def main():
    protocol=js(P/'protocol.json')
    previous=js(S/'objective_gradient_receipt.json')
    assert previous['state']=='COMPONENTS_DEFINED_ZERO_UPDATE_COMPLETE'
    independent=js(S/'independent_arithmetic_receipt.json')
    assert independent['state']=='PASS_INDEPENDENT_NUMPY_ARITHMETIC'
    rows=table(S/'per_record_correction_direction.csv')
    for path,h in previous['source_SHA256'].items():
        assert sha(Path(path))==h;mark(Path(path))
    split=js(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json')
    fit=np.asarray(split['fit_indices'])
    cache=Path(next(k for k in previous['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')))
    with np.load(mark(cache),allow_pickle=False) as z:
        assert z['steps'][0]==0
        ids=z['ids'][fit].copy(); y=z['labels'][fit].copy()
        f=z['CFP'][0,fit].astype(np.float64);o=z['corrected'][0,fit].astype(np.float64)
        g=z['route'][0,fit].astype(np.float64);base=z['prediction'][0,fit].astype(np.float64)
    assert ids.tolist()==split['fit_ids']==[r['record_id'] for r in rows]
    assert np.array_equal(y,[int(r['true_class']) for r in rows])
    actions=np.asarray([r['action'] for r in rows])
    keep=actions=='KEEP_OR_SAFE_INTERVAL';correct=np.isin(actions,['INCREASE_CFP','INCREASE_OCT'])
    cf=actions=='INCREASE_CFP'; oc=actions=='INCREASE_OCT'
    assert (keep.sum(),correct.sum(),cf.sum(),oc.sum())==(449,28,27,1)
    assert np.array_equal(base.argmax(1)==y,keep)

    # Instantiate only the initialization constants. Never call a module forward.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0); hidden=nn.Linear(10,8)
    W=hidden.weight.detach().numpy().copy(); b=hidden.bias.detach().numpy().copy()
    initial={'hidden.weight':hashlib.sha256(W.tobytes()).hexdigest(), 'hidden.bias':hashlib.sha256(b.tobytes()).hexdigest()}
    for k,v in initial.items():assert previous['state_before'][k]==v
    x=np.concatenate((f-f.mean(1,keepdims=True),o-o.mean(1,keepdims=True),g),axis=1)
    z=x@W.astype(np.float64).T+b.astype(np.float64)
    h=.5*z*(1+erf(z/np.sqrt(2.)))
    H=np.column_stack((h,np.ones(len(h))))
    v=f-o; scale=g.prod(1)/g.sum(1)
    score_delta=v*scale[:,None]
    rival=np.arange(4)[None,:]!=y[:,None]
    margin_delta=(score_delta[np.arange(len(y)),y,None]-score_delta)[rival].reshape(-1,3)
    Jmargin=margin_delta[:,:,None]*H[:,None,:]
    err=softmax(base,axis=1);err[np.arange(len(y)),y]-=1
    ce_delta=(err*score_delta).sum(1)
    Jce=ce_delta[:,None]*H
    G=Jce[correct].mean(0)
    groups={'increase_CFP':Jce[cf].mean(0),'increase_OCT':Jce[oc].mean(0),'pcv_correction':Jce[correct&(y==2)].mean(0),'wet_correction':Jce[correct&(y==3)].mean(0)}
    with np.load(mark(S/'zero_update_gradients_NOT_WEIGHTS.npz'),allow_pickle=False) as z:
        saved={k:z[k].copy() for k in z.files}
    assert np.count_nonzero(saved['correction_gradient'][:88])==0
    errors={'correction':float(np.max(np.abs(G-saved['correction_gradient'][88:])))}
    for name,q in groups.items():errors[name]=float(np.max(np.abs(q-saved[name][88:])))
    delta_error=float(np.max(np.abs(H@(-saved['correction_gradient'][88:])-[float(r['delta_direction']) for r in rows])))
    tol=protocol['reconstruction_tolerances_fixed_before_run']
    assert max(errors.values())<=tol['saved_gradient_max_absolute_error'],errors
    assert delta_error<=tol['saved_direction_delta_max_absolute_error'],delta_error
    comp=base.copy();comp[np.arange(len(y)),y]=-np.inf; strongest=comp.argmax(1)
    nearest_coeff=score_delta[np.arange(len(y)),y]-score_delta[np.arange(len(y)),strongest]
    nearest_J=nearest_coeff[:,None]*H
    mixed=keep&(margin_delta.min(1)<0)&(margin_delta.max(1)>0)
    singular=np.linalg.svd(H[mixed],compute_uv=False)
    rank=int(np.linalg.matrix_rank(H[mixed]))
    structural=dict(mixed_sign_protected_records=int(mixed.sum()),forced_zero_delta_row_rank=rank,singular_values=singular.tolist(),active_initial_dimensions=9,all_margin_constraints_force_zero_tangent=rank==9,note='Both signs require H_i*d=0. Full column rank forces all9 active coordinates zero. Other88 coordinates have zero first derivative at this initialization.')
    protectrows={'NONE':np.zeros((0,9)),'ALL_THREE_TRUE_CLASS_MARGINS':-Jmargin[keep].reshape(-1,9),'BASELINE_STRONGEST_COMPETITOR_MARGIN':-nearest_J[keep]}
    solutions=[];summaries=[];certs=[]
    Gn=normalize(np.stack([groups['increase_CFP'],groups['increase_OCT']]))
    for protect_name, individual in itertools.product(protectrows,[False,True]):
        pname='EVERY_CORRECTION_RECORD_NONINCREASING_CE' if individual else 'GROUP_MEANS_ONLY'
        case=protect_name+'__'+pname
        pieces=[normalize(protectrows[protect_name])]
        if individual:pieces.append(normalize(Jce[correct]))
        A0=np.concatenate(pieces)
        A=np.vstack((np.column_stack((A0,np.zeros(len(A0)))),np.column_stack((Gn,np.ones(2)))))
        b0=np.zeros(len(A)); c=np.r_[np.zeros(9),-1.]
        lower=np.r_[np.full(9,-1.),0.];upper=np.r_[np.ones(9),np.inf]
        res=linprog(c,A_ub=A,b_ub=b0,bounds=list(zip(lower,upper)),method='highs',options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        assert res.success,(case,res.message)
        d=res.x[:9]; t=float(res.x[9]); q=res.ineqlin.marginals;ql=res.lower.marginals;qu=res.upper.marginals
        primal=max(0.,float((A@res.x-b0).max()),float((lower-res.x).max()),float((res.x-upper).max()))
        station=float(np.max(np.abs(c-A.T@q-ql-qu)))
        dual=float(b0@q+lower@ql+upper[np.isfinite(upper)]@qu[np.isfinite(upper)])
        gap=abs(float(c@res.x)-dual)
        signerr=max(0.,float(q.max()),float((-ql).max()),float(qu.max()))
        assert max(primal,station,gap,signerr)<1e-7,(case,primal,station,gap,signerr)
        margin_dot=Jmargin@d; cedot=Jce@d; nearest_dot=nearest_J@d
        row=dict(case=case,protection=protect_name,correction_requirement=pname,max_common_normalized_descent=t,direction_L2_norm=float(np.linalg.norm(d)),overall_correction_CE_direction=float(G@d),CFP_group_CE_direction=float(groups['increase_CFP']@d),OCT_group_CE_direction=float(groups['increase_OCT']@d),correction_individual_CE_increases=int((cedot[correct]>1e-9).sum()),protected_any_margin_decrease=int((margin_dot[keep].min(1)<-1e-9).sum()),protected_nearest_margin_decrease=int((nearest_dot[keep]<-1e-9).sum()),primal_violation=primal,dual_stationarity_error=station,duality_gap=gap,decision='COMMON_DESCENT_EXISTS_LOCALLY' if t>1e-7 else 'NO_COMMON_DESCENT_ABOVE_NUMERICAL_TOLERANCE',note='No finite step, no parameter assignment, no predictions evaluated; inequalities checked with numerical tolerance')
        summaries.append(row);solutions.append(d)
        certs.append(dict(case=case,solver_status=res.status,solver_message=res.message,solver_iterations=res.nit,objective=float(res.fun),dual_objective=dual,primal_violation=primal,stationarity_error=station,duality_gap=gap,dual_sign_error=signerr,inequality_matrix=A.tolist(),rhs=b0.tolist(),objective_vector=c.tolist(),lower_bound=lower.tolist(),upper_bound=[float(a) if np.isfinite(a) else None for a in upper],primal_solution=res.x.tolist(),inequality_dual=q.tolist(),lower_dual=ql.tolist(),upper_dual=qu.tolist()))
    with (P/'initialization_jacobians_NOT_WEIGHTS.npz').open('xb') as q:
        np.savez_compressed(q,record_ids=ids,labels=y,actions=actions,hidden_features=H,margin_delta_coefficients=margin_delta,margin_jacobian=Jmargin,CE_jacobian=Jce,nearest_margin_jacobian=nearest_J,correction_gradient=G,case_direction_vectors=np.stack(solutions),case_names=np.asarray([x['case'] for x in summaries]))
    csvsave('direction_feasibility_comparison.csv',summaries)
    csvsave('mixed_sign_protected_constraints.csv',[dict(record_id=str(ids[i]),true_class=int(y[i]),coefficient_min=float(margin_delta[i].min()),coefficient_max=float(margin_delta[i].max()),consequence='Any nonzero delta direction decreases at least one protected margin') for i in np.where(mixed)[0]])
    save('linear_program_certificates.json',certs)
    assert all(sha(Path(k))==v for k,v in READS.items())
    assert hashlib.sha256(hidden.weight.detach().numpy().tobytes()).hexdigest()==initial['hidden.weight']
    assert hashlib.sha256(hidden.bias.detach().numpy().tobytes()).hexdigest()==initial['hidden.bias']
    assert hidden.weight.grad is None and hidden.bias.grad is None and not torch.cuda.is_initialized()
    save('execution_receipt.json',dict(state='COMPLETE_TANGENT_FEASIBILITY_ONLY',source_SHA256=READS,initial_constant_hashes=initial,reconstruction_gradient_max_errors=errors,reconstruction_delta_direction_max_error=delta_error,structural_certificate=structural,case_summary=summaries,versions=dict(numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__),original_model_loaded=False,model_forward_calls=0,backward_calls=0,parameter_updates=0,optimizer_instances=0,finite_step_predictions=False,DEV79=False,Test=False,internal122=False,patient_independence='UNKNOWN',elapsed_seconds=time.monotonic()-START))
    print(json.dumps(dict(structure=structural,reconstruction_errors=errors,delta_error=delta_error,cases=summaries,elapsed_seconds=time.monotonic()-START),ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),parameter_updates=0,auto_retry=False));raise
