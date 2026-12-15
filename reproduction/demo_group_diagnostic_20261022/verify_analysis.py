"""Independent CPU cross-check of saved arrays, tables and intervention mechanics."""
import ast
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import torch

P=Path(__file__).resolve().parent; ROOT=P.parents[1]; D=P/'verified_download'
sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate, CLASS_NAMES
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=np.load(D/'diagnostic_arrays.npz',allow_pickle=False)
r=read(P/'analysis.json'); done=read(D/'completed.json'); proto=read(D/'protocol.json')
checks={}
assert sha(D/'diagnostic_arrays.npz')==done['diagnostic_arrays_sha256']
assert (D/'diagnostic.exit').read_text().strip()=='0'
assert done['state']=='completed' and done['records']==79
for k in ['all79_original_logits_exact','parameters_buffers_unchanged','no_parameter_gradients',
          'source_cache_SHA_unchanged','no_training','no_Test','historical_files_unchanged','server_kept_on']:
    assert done[k] is True
assert all(read(D/'post_status.json').values())
checks['successful_frozen_run_receipts']=True
names=a['condition_names'].tolist(); ids=a['ids'].tolist(); labels=a['labels']; z=a['condition_scores']
assert len(set(ids))==79 and z.shape==(79,16,4) and names==proto['conditions']==r['conditions']
lookup={v:i for i,v in enumerate(ids)}; old=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
hist=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
base=np.load(old/'prepare/baseline_validation.npz',allow_pickle=False)
for k in ['ids','labels','scores']:assert np.array_equal(a[k],hist[k])
for k in ['ids','labels']:assert np.array_equal(a[k],base[k])
assert np.array_equal(z[:,0],hist['scores']) and np.array_equal(a['baseline_scores'],base['scores'])
pred=z.argmax(2); bp=base['scores'].argmax(1); correct=pred[:,0]==labels
focus=np.isin(labels,[1,2])&(pred[:,0]==3)
assert [(focus&(labels==c)).sum() for c in [1,2]]==[8,10]
checks['all79_exact_historical_reproduction_and_18_errors']=True
metric_rows=rows(P/'condition_metrics.csv'); assert len(metric_rows)==17
for row in metric_rows:
    name=row['condition']; zz=base['scores'] if name=='EI_MSRA_baseline' else z[:,names.index(name)]
    result=evaluate(zz,labels)['metrics']['softmax']; pp=zz.argmax(1)
    for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
        assert abs(float(row[key])-result[key])<1e-14
        assert abs(r['metrics'][name]['metrics'][key]-result[key])<1e-14
    counts={'corrected_vs_DeMo':int((~correct&(pp==labels)).sum()),
        'new_errors_vs_DeMo':int((correct&(pp!=labels)).sum()),
        'known18_corrected':int((focus&(pp==labels)).sum()),
        'corrected_vs_EI':int(((bp!=labels)&(pp==labels)).sum()),
        'new_errors_vs_EI':int(((bp==labels)&(pp!=labels)).sum())}
    for key,value in counts.items():assert int(row[key])==r['metrics'][name][key]==value
    assert result['confusion_matrix']==r['metrics'][name]['metrics']['confusion_matrix']
checks['all17_metric_rows_and_correction_harm_counts']=True
long=rows(P/'all79_all_conditions.csv'); assert len(long)==1264
seen=set()
prob=np.exp(z.astype(float)-z.max(2,keepdims=True));prob/=prob.sum(2,keepdims=True)
for row in long:
    i=lookup[row['ID']];j=names.index(row['condition']);assert (i,j) not in seen;seen.add((i,j))
    assert row['true']==CLASS_NAMES[int(labels[i])] and row['pred']==CLASS_NAMES[int(pred[i,j])]
    assert row['EI_pred']==CLASS_NAMES[int(bp[i])] and row['original_DeMo_pred']==CLASS_NAMES[int(pred[i,0])]
    for c,name in enumerate(CLASS_NAMES):assert abs(float(row['prob_'+name])-prob[i,j,c])<1e-14
    for g,name in enumerate(['cfp','oct','joint']):
        assert float(row['original_gate_'+name])==a['gates'][i,g]
        assert float(row['applied_gate_'+name])==a['applied_gates'][i,j,g]
    for key,val in {'known18':focus[i],'corrected_vs_DeMo':~correct[i]&(pred[i,j]==labels[i]),
                    'new_error_vs_DeMo':correct[i]&(pred[i,j]!=labels[i])}.items():
        assert row[key]==str(bool(val))
detail=read(P/'known18_details.json'); wide=rows(P/'known18_predictions.csv')
assert {v['ID'] for v in detail}=={v['ID'] for v in wide}==set(a['ids'][focus])
for item in detail:
    i=lookup[item['ID']]
    assert item['gates']==a['gates'][i].tolist()
    assert np.allclose(item['original_softmax'],prob[i,0],atol=1e-14,rtol=0)
    for j,name in enumerate(names):
        assert item['interventions'][name]['pred']==CLASS_NAMES[int(pred[i,j])]
        assert np.allclose(item['interventions'][name]['probabilities'],prob[i,j],atol=1e-14,rtol=0)
checks['all1264_case_rows_and_18_focus_records']=True
gate=a['gates'];used=a['applied_gates'];expect={}
for name in names[:8]:expect[name]=gate
expect['gate_uniform']=np.full_like(gate,1/3)
expect['gate_global_mean']=np.broadcast_to(a['global_mean_gate'].astype(np.float32),gate.shape)
for name,ix in [('gate_swap_cfp_oct',[1,0,2]),('gate_swap_cfp_joint',[2,1,0]),('gate_swap_oct_joint',[0,2,1])]:expect[name]=gate[:,ix]
for g,name in enumerate(['cfp','oct','joint']):
    value=np.zeros_like(gate);value[:,g]=1;expect['gate_onehot_'+name]=value
for j,name in enumerate(names):assert np.array_equal(used[:,j],expect[name])
assert np.array_equal(a['weighted'],a['experts']*gate[:,:,None])
assert np.allclose(gate.sum(1),1,atol=2e-7,rtol=0)
assert np.allclose(gate.mean(0,dtype=float),r['gate_statistics']['all']['mean'],rtol=0,atol=1e-14)
# Directly inspect current helper input masks on CPU without running a classifier.
sys.path.insert(0,str(P));from interventions import inputs
values=inputs(torch.from_numpy(a['experts']),torch.from_numpy(gate),torch.from_numpy(a['weighted']),torch.from_numpy(a['global_mean_gate']))
for j,name in enumerate(names):
    xx,gg=values[name];assert np.array_equal(gg.numpy(),used[:,j])
    if name.startswith('drop_'):
        idx=['cfp','oct','joint'].index(name[5:]);xx_expected=a['weighted'].copy();xx_expected[:,idx]=0
        assert np.array_equal(xx.numpy(),xx_expected)
    if name.startswith('only_'):
        idx=['cfp','oct','joint'].index(name[5:]);xx_expected=np.zeros_like(a['weighted']);xx_expected[:,idx]=a['weighted'][:,idx]
        assert np.array_equal(xx.numpy(),xx_expected)
checks['fixed_gate_rules_and_unrenormalized_feature_masks']=True
neck=torch.from_numpy(a['neck']).to(torch.bfloat16).float().numpy().astype(float)
assert np.array_equal(neck,a['effective_BF16_neck'])
weight=a['effective_BF16_classifier_weight'];contrib=np.stack([neck[:,g]@weight[:,g*64:(g+1)*64].T for g in range(3)],1)
assert np.allclose(contrib,a['post_BN_logit_contributions'],rtol=0,atol=1e-12)
assert np.allclose(contrib.sum(1),a['linear_reference_logits'],rtol=0,atol=1e-12)
error=float(np.abs(contrib.sum(1)-a['scores']).max())
assert error==done['post_BN_linear_reconstruction_max_BF16_rounding_error']
assert error<=np.abs(contrib.sum(1)).max()/128+.001
checks['effective_BF16_operand_contribution_reconstruction']=True
verified=[];remote_only=[]
for path,h in proto['source_SHA256'].items():
    candidate=ROOT/path
    if not candidate.exists() and path.startswith('reproduction/demo_paired_screen_20261022/'):
        candidate=old/path.split('reproduction/demo_paired_screen_20261022/',1)[1]
    if candidate.exists():assert sha(candidate)==h;verified.append(path)
    else:remote_only.append(path)
tree=ast.parse((P/'run_diagnostic_v2.py').read_text(encoding='utf8'))
for node in ast.walk(tree):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
        assert node.func.attr not in ['backward','train','step','zero_grad']
checks['available_local_source_hashes_and_no_training_calls']=True
out={'state':'passed','time':datetime.now().astimezone().isoformat(),'checks':checks,
     'locally_rehashed_files':verified,'remote_only_source_hashes_verified_by_run_receipt':remote_only,
     'no_new_inference':True,'verification_scope':'CPU arithmetic and saved artifacts; no training, Test or new model forward.',
     'analysis_sha256':sha(P/'analysis.json'),'case_table_sha256':sha(P/'all79_all_conditions.csv')}
with (P/'independent_verification.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False,indent=2))
