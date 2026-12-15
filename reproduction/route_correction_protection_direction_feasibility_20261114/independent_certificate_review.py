"""NumPy-only KKT, row-construction and per-record checks; no solver rerun."""
from pathlib import Path
import csv, json, hashlib, time
import numpy as np
P=Path(__file__).resolve().parent;T=time.monotonic();READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def normalize(a):
    n=np.linalg.norm(a,axis=1);return a[n>0]/n[n>0,None]
r=js(P/'execution_receipt.json');certs=js(P/'linear_program_certificates.json')
with np.load(mark(P/'initialization_jacobians_NOT_WEIGHTS.npz'),allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
ids=a['record_ids'];y=a['labels'];actions=a['actions'];H=a['hidden_features'];M=a['margin_jacobian'];C=a['CE_jacobian'];N=a['nearest_margin_jacobian']
keep=actions=='KEEP_OR_SAFE_INTERVAL';correct=np.isin(actions,['INCREASE_CFP','INCREASE_OCT'])
cf=actions=='INCREASE_CFP';oc=actions=='INCREASE_OCT'
assert (len(ids),keep.sum(),correct.sum(),cf.sum(),oc.sum())==(488,449,28,27,1)
mixed=keep&(a['margin_delta_coefficients'].min(1)<0)&(a['margin_delta_coefficients'].max(1)>0)
singular=np.linalg.svd(H[mixed],compute_uv=False)
assert np.linalg.matrix_rank(H[mixed])==9
assert np.allclose(singular,r['structural_certificate']['singular_values'],rtol=1e-14,atol=1e-14)
G=C[correct].mean(0); assert np.allclose(G,a['correction_gradient'],rtol=0,atol=1e-15)
Gn=normalize(np.stack([C[cf].mean(0),C[oc].mean(0)]))
allrows=[];reviews=[]
for ix,c in enumerate(certs):
    case=c['case'];protection=case.split('__')[0];individual=case.endswith('EVERY_CORRECTION_RECORD_NONINCREASING_CE')
    protection_rows={'NONE':np.zeros((0,9)),'ALL_THREE_TRUE_CLASS_MARGINS':-M[keep].reshape(-1,9),'BASELINE_STRONGEST_COMPETITOR_MARGIN':-N[keep]}[protection]
    pieces=[normalize(protection_rows)]
    if individual:pieces.append(normalize(C[correct]))
    z=np.concatenate(pieces)
    expected=np.vstack((np.column_stack((z,np.zeros(len(z)))),np.column_stack((Gn,np.ones(2)))))
    A=np.asarray(c['inequality_matrix']);assert np.array_equal(expected,A)
    b=np.asarray(c['rhs']);obj=np.asarray(c['objective_vector']);x=np.asarray(c['primal_solution'])
    q=np.asarray(c['inequality_dual']);ql=np.asarray(c['lower_dual']);qu=np.asarray(c['upper_dual'])
    low=np.asarray(c['lower_bound']);up=np.asarray([np.inf if v is None else v for v in c['upper_bound']])
    primal=max(0.,float((A@x-b).max()),float((low-x).max()),float((x-up).max()))
    station=float(np.max(np.abs(obj-A.T@q-ql-qu)))
    dual=float(b@q+low@ql+up[np.isfinite(up)]@qu[np.isfinite(up)])
    gap=abs(float(obj@x)-dual)
    sign=max(0.,float(q.max()),float((-ql).max()),float(qu.max()))
    complement=max(float(np.max(np.abs(q*(b-A@x)))),float(np.max(np.abs(ql*(x-low)))),float(np.max(np.abs(qu[np.isfinite(up)]*(up[np.isfinite(up)]-x[np.isfinite(up)])))))
    assert max(primal,station,gap,sign,complement)<1e-7
    d=x[:9];assert np.array_equal(d,a['case_direction_vectors'][ix])
    md=M@d;nd=N@d;cd=C@d
    positive=int((cd[correct]>1e-9).sum());negative=int((cd[correct]<-1e-9).sum());zero=int((np.abs(cd[correct])<=1e-9).sum())
    summary=r['case_summary'][ix]
    assert positive==summary['correction_individual_CE_increases']
    assert int((md[keep].min(1)<-1e-9).sum())==summary['protected_any_margin_decrease']
    assert int((nd[keep]<-1e-9).sum())==summary['protected_nearest_margin_decrease']
    reviews.append(dict(case=case,state='PASS',primal_violation=primal,stationarity_error=station,duality_gap=gap,dual_sign_error=sign,complementarity_error=complement,correction_CE_decreases=negative,correction_CE_increases=positive,correction_CE_flat=zero))
    for i in range(len(ids)):
        allrows.append(dict(case=case,record_id=str(ids[i]),true_class=int(y[i]),action=str(actions[i]),delta_direction=float(H[i]@d),CE_direction=float(cd[i]),min_true_margin_direction=float(md[i].min()),max_true_margin_direction=float(md[i].max()),strongest_competitor_margin_direction=float(nd[i]),note='Hypothetical tangent derivative only; no weights applied and no new prediction'))
with (P/'per_record_direction_diagnostics.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
for k,v in r['source_SHA256'].items():assert sha(Path(k))==v
out=dict(state='PASS_INDEPENDENT_VECTOR_CERTIFICATE_CHECK',six_cases=reviews,mixed_sign_count=int(mixed.sum()),mixed_sign_row_rank=9,singular_values=singular.tolist(),source_SHA256=READS,all_previous_inputs_unchanged=True,model_forward_calls=0,solver_reruns=0,parameter_updates=0,finite_step_predictions=False,DEV79=False,Test=False,elapsed_seconds=time.monotonic()-T)
with (P/'independent_review_receipt.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({k:v for k,v in out.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))
