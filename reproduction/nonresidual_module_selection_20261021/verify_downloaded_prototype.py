"""Independent CPU checks on downloaded head responses and validation records."""
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
from sklearn.metrics import (average_precision_score,roc_auc_score,confusion_matrix,
                             precision_recall_fscore_support)

ROOT=Path(__file__).resolve().parent
FILES=ROOT/'verified_small'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metric(s,y):
    cm=confusion_matrix(y,s.argmax(1),labels=list(range(4)))
    tp=cm.diagonal().astype(float);fn=cm.sum(1)-tp;fp=cm.sum(0)-tp;tn=cm.sum()-tp-fn-fp
    recall=tp/(tp+fn);spec=tn/(tn+fp)
    s2=np.divide(2*recall*spec,recall+spec,out=np.zeros(4),where=recall+spec>0)
    p,r,f,_=precision_recall_fscore_support(y,s.argmax(1),labels=list(range(4)),zero_division=0)
    return dict(mAP=float(average_precision_score(np.eye(4)[y],s,average='macro')),
        mAUC=float(roc_auc_score(np.eye(4)[y],s,average='macro')),mS2=float(s2.mean()),
        Precision=float(p.mean()),Recall=float(r.mean()),F1=float(f.mean()),accuracy=float(tp.sum()/cm.sum()),
        confusion_matrix=cm.tolist(),recall=recall.tolist(),
        class_AP=average_precision_score(np.eye(4)[y],s,average=None).tolist())

completed=read(FILES/'screen/completed.json')
assert completed['state']=='completed' and completed['head_updates']==1470
assert (FILES/'pipeline_logs/prototype_evidence_seed0_screen_20261021.exit').read_text().strip()=='0'
assert not (FILES/'screen/failed.json').exists()
feature=torch.load(FILES/'cached_head_features.pt',map_location='cpu',weights_only=True)
banks=torch.load(FILES/'prototype_banks.pt',map_location='cpu',weights_only=True)
assert banks['training_only'] and banks['passes']==10
assert set(feature['train_ids']).isdisjoint(feature['val_ids'])
assert len(feature['val_ids'])==len(set(feature['val_ids']))==79
for k,b in banks['banks'].items():
    assert b.shape==(2,4,k,768) and torch.isfinite(b).all()
    assert torch.allclose(b.norm(dim=-1),torch.ones(2,4,k),atol=1e-5)
result={'state':'verified','independent_CPU':True,'validation_cases':79,'heads':{}}
for name,key in [('prototype_K3',3),('prototype_K1',1),('pooled_linear','pooled')]:
    rows=[]
    for p in sorted((FILES/'screen'/name).glob('validation_step*.npz')):
        data=np.load(p,allow_pickle=False)
        assert np.array_equal(data['ids'],np.array(feature['val_ids']))
        assert np.array_equal(data['labels'],feature['val_labels'].numpy())
        m=metric(data['scores'],data['labels']);saved=read(p.with_suffix('.json'))
        for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
            assert abs(m[k]-saved['metrics'][k])<1e-12,(name,p,k)
        assert m['confusion_matrix']==saved['metrics']['confusion_matrix']
        rows.append((saved['iteration'],m))
    assert [s for s,_ in rows]==list(range(0,1471,147))
    best=max(rows,key=lambda r:r[1]['mAP'])
    assert best[0]==completed['results'][name]['best_by_raw_mAP']['iteration']
    cp=FILES/f'best_{name}.pt'
    assert digest(cp)==completed['results'][name]['checkpoint_sha256']
    payload=torch.load(cp,map_location='cpu',weights_only=True)
    x=feature['val_features'][key].numpy()
    if name.startswith('prototype'):
        w=payload['state_dict']['weights'].numpy().astype(np.float64)
        w=np.exp(w-w.max(-1,keepdims=True));w/=w.sum(-1,keepdims=True)
        pred=(x.transpose(0,2,1,3).reshape(79,4,-1)*w).sum(-1)/.2
        assert torch.equal(payload['prototype_banks'],banks['banks'][key])
    else:
        x=x.astype(np.float64);x=x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)
        pred=x.reshape(79,-1)@payload['state_dict']['fc.weight'].numpy().T
    saved=np.load(FILES/'screen'/name/f'validation_step{best[0]:04d}.npz')['scores']
    assert np.allclose(pred,saved,atol=3e-6,rtol=3e-6)
    assert np.array_equal(pred.argmax(1),saved.argmax(1))
    result['heads'][name]={'best_iteration':best[0],'best_metrics':best[1],'final_metrics':rows[-1][1],
        'numpy_score_reconstruction_max_abs_error':float(np.abs(pred-saved).max()),
        'accepted':completed['results'][name]['accepted']}
trace=[json.loads(s) for s in (FILES/'screen/head_training.jsonl').read_text().splitlines()]
assert len(trace)==1470 and [r['iteration'] for r in trace]==list(range(1,1471))
assert abs(trace[-1]['lr']-1e-6)<1e-12
assert all(np.isfinite(list(r['CE'].values())).all() for r in trace)
result['source_freeze_receipt']= {k:completed[k] for k in ['frozen_state_unchanged','source_inputs_unchanged',
    'images_unchanged','all_79_baseline_outputs_exact','base_parameter_sha256']}
assert all(result['source_freeze_receipt'][k] for k in ['frozen_state_unchanged','source_inputs_unchanged',
    'images_unchanged','all_79_baseline_outputs_exact'])
(ROOT/'local_independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result,ensure_ascii=False,indent=2))
