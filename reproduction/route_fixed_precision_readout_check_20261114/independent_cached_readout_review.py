"""NumPy readout consistency and counts, no model, no candidate reselection."""
from pathlib import Path
import csv,json,hashlib,time
import numpy as np
from scipy.special import expit
P=Path(__file__).resolve().parent;T=time.monotonic();READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
r=js(P/'execution_receipt.json');assert r['state']=='PASS_FIXED_CPU_FP32_FUNCTIONAL_READOUT'
with np.load(mark(P/'fixed_candidate_readout_NOT_CHECKPOINT.npz'),allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
ids=a['record_ids'];y=a['labels'];f=a['CFP'].astype(np.float64);o=a['corrected_OCT'].astype(np.float64);g=a['original_route'].astype(np.float64);delta=a['candidate_delta'][:,0].astype(np.float64)
wf=expit(np.log(g[:,0])-np.log(g[:,1])+delta)
route=np.column_stack((wf,1-wf))*g.sum(1,keepdims=True)
logits=f*route[:,0,None]+o*route[:,1,None]
route_error=float(np.max(np.abs(route-a['candidate_route'])))
logit_error=float(np.max(np.abs(logits-a['candidate_logits'])))
assert route_error<2e-7 and logit_error<1e-5
old=a['baseline_logits'].argmax(1);pred=a['candidate_logits'].argmax(1)
assert np.array_equal(pred,logits.argmax(1)) and np.array_equal(a['candidate_logits'],a['outer_CPU_BF16_context_logits'])
keep=old==y;fixed=(~keep)&(pred==y);added=keep&(pred!=y)
assert int(keep.sum())==449 and int(fixed.sum())==2 and not added.any()
assert set(ids[fixed].tolist())==set(r['corrected_record_ids'])
assert int((old!=pred).sum())==2
cm0=np.zeros((4,4),dtype=int);cm1=cm0.copy()
for label,p0,p1 in zip(y,old,pred):cm0[label,p0]+=1;cm1[label,p1]+=1
cases=[]
for i in np.where(fixed)[0]:
    row=dict(record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(old[i]),candidate_prediction=int(pred[i]),CFP_prediction=int(f[i].argmax()),corrected_OCT_prediction=int(o[i].argmax()),both_branch_argmax_wrong=bool(f[i].argmax()!=y[i] and o[i].argmax()!=y[i]),original_normalized_CFP_weight=float(g[i,0]/g[i].sum()),candidate_normalized_CFP_weight=float(a['candidate_route'][i,0]/a['candidate_route'][i].sum()),delta=float(delta[i]))
    for k in range(4):row[f'CFP_logit_{k}']=float(f[i,k]);row[f'corrected_OCT_logit_{k}']=float(o[i,k])
    cases.append(row)
with (P/'corrected_case_details.csv').open('x',encoding='utf-8-sig',newline='') as q:
    w=csv.DictWriter(q,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
for path,h in r['source_SHA256'].items():assert sha(Path(path))==h
out=dict(state='PASS_INDEPENDENT_CACHED_READOUT_ARITHMETIC',source_SHA256=READS,route_max_difference=route_error,logit_max_difference=logit_error,argmax_agreement=488,baseline_confusion=cm0.tolist(),candidate_confusion=cm1.tolist(),changed_predictions=2,corrections=2,new_errors=0,corrected_case_details=cases,model_forward_calls=0,parameter_updates=0,step_changed=False,DEV79=False,Test=False,elapsed_seconds=time.monotonic()-T)
with (P/'independent_review_receipt.json').open('x',encoding='utf-8') as q:json.dump(out,q,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({k:v for k,v in out.items() if k!='source_SHA256'},ensure_ascii=False,indent=2))
