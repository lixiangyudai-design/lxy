"""Read saved derivatives only; never imports the model or torch."""
from pathlib import Path
import csv, hashlib, itertools, json, sys
import numpy as np

HOME=Path(__file__).resolve().parent
SRC=HOME/(sys.argv[1] if len(sys.argv)>1 else 'local_cpu_fp32')
OUT=HOME/(sys.argv[2] if len(sys.argv)>2 else 'cpu_analysis')
OUT.mkdir(exist_ok=False)
CLASSES=['no_amd','dry_amd','pcv','wet_amd']
BLOCKS={'shared':slice(0,98336),'CFP_head':slice(98336,123680),'OCT_head':slice(123680,149024),'all':slice(None)}
AXES=['CFP_dry-wet','OCT_native_dry-wet','OCT_corrected_dry-wet','OCT_corrected_pcv-wet']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):
    assert rows
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def cosine(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d else 'UNDEFINED_ZERO_NORM'
receipt=json.loads((SRC/'gradient_runtime_receipt.json').read_text())
assert sha(SRC/'fixed_gradient_vectors.npz')==receipt['vectors_sha256']
z=np.load(SRC/'fixed_gradient_vectors.npz',allow_pickle=False)
prefixes=sorted(k[:-3] for k in z.files if k.endswith('__G'))
norms=[];cosines=[];projections=[];nodes=[];updates=[];free=[];summary={}
for key in prefixes:
    G=z[key+'__G'];H=z[key+'__H'];g=G.mean(0)
    for bn,bs in BLOCKS.items():
        gb=g[bs];den=float(gb@gb)
        for c,cn in enumerate(CLASSES):
            gc=G[c,bs]
            norms.append(dict(state=key,block=bn,source_class=cn,unique_records=int(z['class_unique_counts'][c]),balanced_rows=int(z['class_balanced_rows'][c]),class_mean_loss=float(z[key+'__loss_values'][c]),gradient_norm=float(np.linalg.norm(gc)),gradient_rms=float(np.sqrt(np.mean(gc*gc))),signed_projection_share=float(gc@gb/4/den) if den else 'UNDEFINED_ZERO_NORM'))
        for a,b in itertools.combinations(range(4),2):
            cosines.append(dict(state=key,block=bn,class_a=CLASSES[a],class_b=CLASSES[b],cosine=cosine(G[a,bs],G[b,bs])))
        for ai,an in enumerate(AXES):
            for t,tn in enumerate(CLASSES):
                parts=np.array([-H[ai,t,bs]@G[c,bs]/4 for c in range(4)])
                total=float(-H[ai,t,bs]@gb)
                assert np.isclose(parts.sum(),total,rtol=1e-11,atol=1e-13)
                for c,cn in enumerate(CLASSES):
                    projections.append(dict(state=key,axis=an,target_true_class=tn,parameter_block=bn,loss_source_class=cn,balanced_first_order_axis_effect=float(parts[c]),global_effect=total,definition='-dot(dQ/dtheta,G_class)/4; no update executed; unit scale'))
    for c,cn in enumerate(CLASSES):
        for m,mn in enumerate(['CFP','OCT']):
            node=-z[key+'__node_feature_sum'][c,m]
            nodes.append(dict(state=key,source_class=cn,branch=mn,score_gradient_norm=float(z[key+'__score_gradient_norm'][c,m]),feature_node_gradient_norm=float(z[key+'__node_feature_norm'][c,m]),negative_feature_gradient_vs_learned_mean_residual_cosine=cosine(node,z['learned_feature_directions'][m])))
        for ai,an in enumerate(AXES):
            free.append(dict(state=key,source_and_target_class=cn,axis=an,independent_feature_first_order_effect=float(z[key+'__free_feature_axis_effect'][ai,c]),note='Feature-level diagnostic metric; not comparable in magnitude with parameter-level effect'))
        for bn,bs in BLOCKS.items():
            updates.append(dict(state=key,source_class=cn,block=bn,negative_gradient_vs_observed_parameter_change_cosine=cosine(-G[c,bs],z['parameter_change'][bs]),note='Endpoint alignment only; not causal attribution of 147 historical optimizer steps'))
    summary[key]=dict(loss_values=z[key+'__loss_values'].tolist(),pcv_wet_cosine=cosine(G[2],G[3]),dry_target_OCT_axis_total=float(-H[2,1]@g),dry_target_OCT_axis_by_source=(-H[2,1]@G.T/4).tolist(),dry_target_OCT_axis_by_block={bn:float(-H[2,1,bs]@g[bs]) for bn,bs in BLOCKS.items()},pcv_target_OCT_axis_total=float(-H[3,2]@g),direct_dry_feature_effect=float(z[key+'__free_feature_axis_effect'][2,1]),direct_pcv_feature_effect=float(z[key+'__free_feature_axis_effect'][3,2]))
write('class_gradient_norms.csv',norms)
write('class_gradient_cosines.csv',cosines)
write('class_axis_projection.csv',projections)
write('branch_score_feature_gradients.csv',nodes)
write('observed_parameter_change_alignment.csv',updates)
write('independent_feature_axis_effects.csv',free)
with (OUT/'analysis_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2,allow_nan=False)
with (OUT/'analysis_receipt.json').open('x',encoding='utf-8') as f:
    json.dump(dict(source_vectors=str(SRC/'fixed_gradient_vectors.npz'),source_vectors_SHA256=sha(SRC/'fixed_gradient_vectors.npz'),source_receipt_SHA256=sha(SRC/'gradient_runtime_receipt.json'),states=prefixes,parameter_updates=0,model_forward_calls=0,validation_arrays_read=False,Test_access=False,projection_sum_checks='PASS',zero_norm_cosine='UNDEFINED_ZERO_NORM',signed_share_note='Can be negative or exceed one because classes oppose each other; not historical contribution percentages'),f,indent=2)
print(json.dumps(summary,indent=2))
