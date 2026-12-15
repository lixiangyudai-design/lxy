"""Pure NumPy algebra on existing derivative vectors. No model or optimizer."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import csv,hashlib,json,itertools,time
import numpy as np
P=Path(__file__).resolve().parent;S=P.parent/'cdra_class_gradient_attribution_20261113/native_cuda'
START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8'))
def output(n,rows):
    assert rows
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def cos(a,b):
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm else 'UNDEFINED_ZERO_NORM'
protocol=read(P/'protocol.json');receipt=read(S/'gradient_runtime_receipt.json');manifest=read(S/'parameter_manifest.json')
source=S/'fixed_gradient_vectors.npz';READS[str(source)]=sha(source);assert READS[str(source)]==receipt['vectors_sha256']
assert all(c['native_all610_exact'] is True for c in receipt['checks'] if c['precision']=='CUDA_BF16')
z=np.load(source,allow_pickle=False);classes=manifest['classes'];axes=manifest['axes']
blocks={'shared':slice(0,98336),'CFP_head':slice(98336,123680),'OCT_head':slice(123680,149024),'all':slice(None)}
rng=np.random.default_rng(0);primary=[tuple(map(int,rng.permutation([j for j in range(4) if j!=i]))) for i in range(4)]
ordersets=[list(itertools.permutations([j for j in range(4) if j!=i])) for i in range(4)]
save('primary_reference_order.json',{classes[i]:[classes[j] for j in primary[i]] for i in range(4)})
normrows=[];axisrows=[];lossrows=[];cosrows=[];traces=[];sensitivity=[];summaries={};saved={}
def project_coeff(K,orders):
    A=np.eye(4)
    for i in range(4):
        for j in orders[i]:
            dot=float(A[i]@K[:,j]);den=float(K[j,j])
            if den>0 and dot<0:A[i,j]-=dot/den
    return A
for state in protocol['states']:
    G=z[state+'__G'];H=z[state+'__H'];assert G.shape==(4,149024) and H.shape==(4,4,149024)
    assert np.isfinite(G).all() and np.isfinite(H).all()
    F=G/4;original=F.sum(0);assert np.array_equal(original,G.mean(0))
    K=F@F.T;A=project_coeff(K,primary);projected=A@F;d=projected.sum(0);b=A.sum(0)
    # Independent full-coordinate execution validates compressed order calculations.
    direct=F.copy()
    for i in range(4):
        for j in primary[i]:
            dot=float(direct[i]@F[j]);den=float(F[j]@F[j]);before=float(np.linalg.norm(direct[i]))
            if den>0 and dot<0:direct[i]-=dot/den*F[j]
            traces.append(dict(state=state,task=classes[i],reference=classes[j],conflicting=dot<0,zero_reference=den==0,dot_before=dot,norm_before=before,norm_after=float(np.linalg.norm(direct[i]))))
    diff=float(np.max(abs(direct-projected)));assert diff<1e-12
    for bn,s in blocks.items():
        for i,c in enumerate(classes):
            n0=float(np.linalg.norm(F[i,s]));n1=float(np.linalg.norm(projected[i,s]))
            normrows.append(dict(state=state,block=bn,component=c,original_norm=n0,projected_norm=n1,retained_ratio=n1/n0 if n0 else 'UNDEFINED_ZERO_NORM',direction_cosine=cos(F[i,s],projected[i,s])))
        n0=float(np.linalg.norm(original[s]));n1=float(np.linalg.norm(d[s]))
        normrows.append(dict(state=state,block=bn,component='total',original_norm=n0,projected_norm=n1,retained_ratio=n1/n0 if n0 else 'UNDEFINED_ZERO_NORM',direction_cosine=cos(original[s],d[s])))
    for i,j in itertools.combinations(range(4),2):cosrows.append(dict(state=state,class_a=classes[i],class_b=classes[j],original_cosine=cos(F[i],F[j]),projected_cosine=cos(projected[i],projected[j])))
    for i,c in enumerate(classes):lossrows.append(dict(state=state,class_name=c,original_loss_direction=float(-G[i]@original),projected_loss_direction=float(-G[i]@d),note='negative=local loss decrease, not observed loss'))
    lossrows.append(dict(state=state,class_name='balanced_mean',original_loss_direction=float(-original@original),projected_loss_direction=float(-original@d),note='negative=local loss decrease, not observed loss'))
    for ai,an in enumerate(axes):
        for t,cn in enumerate(classes):
            for bn,s in blocks.items():axisrows.append(dict(state=state,axis=an,target_true_class=cn,block=bn,original_margin_direction=float(-H[ai,t,s]@original[s]),projected_margin_direction=float(-H[ai,t,s]@d[s]),note='unit-scale differential only, no feature or parameter update'))
            assert np.isclose(sum(-H[ai,t,s]@d[s] for n,s in blocks.items() if n!='all'),-H[ai,t]@d,atol=1e-12,rtol=1e-12)
    # All row-wise order combinations, using only four-dimensional coefficients.
    HF=H@F.T;GF=G@F.T;record=[]
    for index,orders in enumerate(itertools.product(*ordersets)):
        aa=project_coeff(K,orders);bb=aa.sum(0);margin=-(HF@bb);loss=-(GF@bb)
        norm=float(np.sqrt(max(0,bb@K@bb)))
        row=dict(state=state,order_id=index,reference_orders=';'.join(''.join(map(str,x)) for x in orders),primary=tuple(orders)==tuple(primary),total_norm=norm,total_retained_ratio=norm/np.linalg.norm(original),cosine_to_original=float(np.ones(4)@K@bb/(np.linalg.norm(original)*norm)) if norm else 'UNDEFINED_ZERO_NORM',dry_OCT_dry_wet=float(margin[2,1]),pcv_OCT_pcv_wet=float(margin[3,2]),wet_OCT_pcv_wet=float(margin[3,3]),wet_OCT_dry_wet=float(margin[2,3]),balanced_loss_direction=float(-np.ones(4)@K@bb))
        for c,v in zip(classes,loss):row[c+'_loss_direction']=float(v)
        sensitivity.append(row);record.append(row)
    assert len(record)==1296 and sum(x['primary'] for x in record)==1
    fields=['total_retained_ratio','cosine_to_original','dry_OCT_dry_wet','pcv_OCT_pcv_wet','wet_OCT_pcv_wet','wet_OCT_dry_wet','balanced_loss_direction']+[c+'_loss_direction' for c in classes]
    ranges={}
    for field in fields:
        a=np.array([x[field] for x in record],dtype=float);assert np.isfinite(a).all()
        ranges[field]=dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),negative=int((a<0).sum()),zero=int((a==0).sum()),positive=int((a>0).sum()))
    summaries[state]=dict(original_norm=float(np.linalg.norm(original)),primary_norm=float(np.linalg.norm(d)),retained_ratio=float(np.linalg.norm(d)/np.linalg.norm(original)),cosine_to_original=cos(original,d),primary_dry_margin=float(-H[2,1]@d),primary_pcv_margin=float(-H[3,2]@d),primary_loss_direction=(-G@d).tolist(),primary_balanced_loss_direction=float(-original@d),direct_versus_Gram_max_difference=diff,all_orders=ranges)
    saved[state+'__projected_gradient_components']=projected;saved[state+'__total_direction']=d;saved[state+'__coefficients']=A
assert all(sha(Path(p))==h for p,h in READS.items())
output('primary_gradient_norms.csv',normrows);output('primary_class_loss_directions.csv',lossrows);output('primary_margin_directions.csv',axisrows);output('primary_gradient_cosines.csv',cosrows);output('primary_projection_trace.csv',traces);output('all_reference_order_sensitivity.csv',sensitivity)
save('projection_summary.json',summaries)
with (P/'projected_directions_NOT_MODEL_WEIGHTS.npz').open('xb') as f:np.savez_compressed(f,**saved)
save('execution_receipt.json',dict(state='VECTOR_ARITHMETIC_COMPLETE',elapsed_seconds=time.monotonic()-START,input_SHA256=READS,parameter_updates=0,model_forward_calls=0,optimizer_instances=0,new_autograd_calls=0,server_calls=0,development_arrays_read=False,Test_access=False,source_arrays_used=['BF16_step0000__G','BF16_step0000__H','BF16_step0147__G','BF16_step0147__H'],no_parameter_arrays_read=True,arithmetic_dtype='float64',order_sensitivity_cases=1296,orders_selected_by_outcome=False))
print(json.dumps(summaries,indent=2))
