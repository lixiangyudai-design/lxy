"""Recompute all saved metrics with the same audited probability evaluator."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
from reproduction.shared_gate_control_20261019 import tensor_hash
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

D=P/'verified_download';cfg=read(P/'protocol.json');done=read(D/'run/completed.json')
assert done['state']=='completed' and done['iterations']==1470
assert not (D/'run/failed.json').exists() and read(D/'server_post_verification.json')['state']=='passed'
for phase in ['prepare','run']:assert (D/f'logs/{phase}.exit').read_text().strip()=='0'
for k in ['base_and_historical_files_unchanged','source_cache_images_unchanged','only_demo_optimized','server_kept_on','no_Test']:assert done[k]
assert sha(ROOT/cfg['metrics_source'])==cfg['metrics_sha256']
base=np.load(D/'prepare/baseline_val.npz',allow_pickle=False)
historical=np.load(ROOT/'reproduction/demo_paired_screen_20261022/verified_download/prepare/baseline_validation.npz',allow_pickle=False)
assert all(np.array_equal(base[k],historical[k]) for k in ['ids','labels','scores'])
A=evaluate(base['scores'],base['labels'])['metrics']['softmax']
independent=np.load(ROOT/'reproduction/demo_paired_screen_20261022/verified_download/run/demo/validation_step0441.npz',allow_pickle=False)
assert np.array_equal(independent['ids'],base['ids']) and np.array_equal(independent['labels'],base['labels'])
B=evaluate(independent['scores'],base['labels'])['metrics']['softmax']
controls=read(D/'controls.json')
for name,m in [('A_EI_MSRA',A),('B_independent_DeMo441',B)]:
    for k,v in m.items():assert np.allclose(v,controls[name][k],rtol=0,atol=1e-12)
rows=[];csvrows=[];classrows=[]
for step in cfg['validation_steps']:
    path=D/f'run/validation_step{step:04d}.npz';a=np.load(path,allow_pickle=False)
    assert all(np.array_equal(a[k],base[k]) for k in ['ids','labels'])
    assert np.array_equal(a['ei_logits'],base['scores'])
    reconstructed=a['ei_logits'].astype(np.float32)+np.float32(cfg['alpha'])*a['delta_logits'].astype(np.float32)
    assert np.array_equal(a['scores'],reconstructed),'Prediction not equal to EI+alpha*delta'
    m=evaluate(a['scores'],a['labels'])['metrics']['softmax'];stored=read(path.with_suffix('.json'))
    for k,v in m.items():assert np.allclose(v,stored['metrics'][k],rtol=0,atol=1e-12),(step,k)
    ce=float(torch.nn.functional.cross_entropy(torch.from_numpy(a['scores']),torch.from_numpy(a['labels']).long()))
    assert abs(ce-stored['validation_CE'])<1e-7
    assert stored['iteration']==step
    row=dict(stored,metrics=m);rows.append(row)
    csvrows.append({'model':'C_residual_DeMo','iteration':step,**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},'validation_CE':ce,'best_iteration':stored['best_iteration']})
    for i,name in enumerate(cfg['class_order']):
        classrows.append({'iteration':step,'class':name,'support':m['class_support'][i],
            'Precision':m['class_precision'][i],'Recall':m['recall'][i],'F1':m['class_F1'][i],
            'AP':m['class_AP'][i],'AUC':m['class_AUC'][i],'Specificity':m['specificity'][i]})
    best_so_far=max(rows,key=lambda r:r['metrics']['mAP'])
    assert best_so_far['iteration']==stored['best_iteration']
best=max(rows,key=lambda r:r['metrics']['mAP']);assert best['iteration']==done['best']['iteration']
for kind,row in [('best',best),('final',rows[-1])]:
    f=D/f'run/{kind}_head.pt';payload=torch.load(f,map_location='cpu',weights_only=True)
    assert sha(f)==done[f'{kind}_checkpoint_sha256']
    assert payload['iteration']==row['iteration'] and payload['class_order']==cfg['class_order']
    assert payload['base_checkpoint_sha256']==cfg['baseline_checkpoint_sha256']
    assert all(torch.isfinite(t).all() for t in payload['state_dict'].values())
    assert tensor_hash(payload['state_dict'].items())==row['head_state_sha256']
    assert abs(float(payload['state_dict']['alpha'])-cfg['alpha'])<1e-8
init=torch.load(D/'initial_residual.pt',map_location='cpu',weights_only=True)
final=torch.load(D/'run/final_head.pt',map_location='cpu',weights_only=True)
assert not torch.equal(init['state_dict']['demo.classifier.weight'],final['state_dict']['demo.classifier.weight'])
assert sha(D/'initial_residual.pt')==read(D/'prepare/initialization.json')['file_sha256']
original_initial=torch.load(ROOT/cfg['initial_demo'],map_location='cpu',weights_only=True)
assert all(torch.equal(init['state_dict']['demo.'+k],t) for k,t in original_initial['state_dict'].items())
meta=torch.load(ROOT/'reproduction/demo_paired_screen_20261022/verified_download/cache/metadata.pt',map_location='cpu',weights_only=True)
train=np.load(D/'prepare/baseline_train.npz',allow_pickle=False)
assert train['ids'].tolist()==meta['train']['ids'] and np.array_equal(train['labels'],meta['train']['labels'].numpy())
trace=[json.loads(s) for s in (D/'run/training.jsonl').read_text().splitlines()];assert len(trace)==1470
g=torch.Generator().manual_seed(0);balanced=meta['balanced_index'];perm=balanced[torch.randperm(len(balanced),generator=g)];cursor=0
for step,row in enumerate(trace,1):
    if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=g)];cursor=0
    ix=perm[cursor:cursor+8];cursor+=8
    assert row['iteration']==step and row['indices']==ix.tolist()
    assert row['labels']==meta['train']['labels'][ix].tolist()
    assert row['alpha']==cfg['alpha'] and np.isfinite(row['CE'])
    assert row['ordered_row_sha256']==hashlib.sha256(''.join(meta['train']['row_sha256'][i] for i in ix.tolist()).encode()).hexdigest()
    lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/1323))
    assert abs(row['lr']-lr)<1e-15
M=best['metrics'];tol=1e-10
accepted=bool(M['mAP']>A['mAP']+tol and M['mS2']>=A['mS2']-tol and all(M['recall'][i]>=A['recall'][i]-tol for i in [1,2]))
assert accepted==done['accepted']
result={'state':'passed','controls':{'A_EI_MSRA':A,'B_independent_DeMo441':B},'best':best,'final':rows[-1],
    'accepted':accepted,'all11_probability_metrics_and_losses_recomputed':True,'all_final_logits_exact_residual_formula':True,
    'all1470_sampler_LR_records_verified':True,'initial_untrained_DeMo_exact':True,
    'best_final_checkpoint_SHA_and_tensor_hash_verified':True,'final_classifier_parameters_changed':True,
    'baseline_all79_exact':True,'development_validation_only':True,'no_Test':True}
with (P/'independent_verification.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
for row in csvrows:
    step=row['iteration']
    row['training_CE_at_step']=trace[step-1]['CE'] if step else ''
    row['training_CE_previous147_mean']=float(np.mean([t['CE'] for t in trace[max(0,step-147):step]])) if step else ''
comparison=[]
for name,step,m in [('A_EI_MSRA','accepted',A),('B_independent_DeMo',441,B),
                    ('C_residual_best',best['iteration'],best['metrics']),('C_residual_final',1470,rows[-1]['metrics'])]:
    comparison.append(dict(model=name,iteration=step,**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
for name,values in [('validation_metrics.csv',csvrows),('per_class_metrics.csv',classrows)]:
    with (P/name).open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
with (P/'comparison_metrics.csv').open('x',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
print(json.dumps(result,indent=2))
