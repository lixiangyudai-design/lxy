"""Independent CPU audit of small downloaded paired-screen artifacts."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, precision_recall_fscore_support

OUT = Path(__file__).resolve().parent
DATA = OUT/'verified_download'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def state_hash(state):
    h = hashlib.sha256()
    for n,t in sorted(state.items()):
        x=t.detach().cpu().contiguous()
        h.update(n.encode()); h.update(str(x.dtype).encode()); h.update(str(tuple(x.shape)).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def metrics(scores,y):
    assert scores.shape==(79,4) and np.isfinite(scores).all()
    cm=confusion_matrix(y,scores.argmax(1),labels=range(4)); tp=cm.diagonal()
    rec=tp/cm.sum(1); tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp
    spec=tn/(cm.sum()-cm.sum(1)); s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=rec+spec>0)
    p,r,f,_=precision_recall_fscore_support(y,scores.argmax(1),labels=range(4),zero_division=0)
    onehot=np.eye(4)[y]
    return dict(mAP=float(average_precision_score(onehot,scores,average='macro')),
        mAUC=float(roc_auc_score(onehot,scores,average='macro')),mS2=float(s2.mean()),
        Precision=float(p.mean()),Recall=float(r.mean()),F1=float(f.mean()),accuracy=float(tp.sum()/len(y)),
        confusion_matrix=cm.tolist(),recall=rec.tolist(),specificity=spec.tolist(),class_S2=s2.tolist(),
        class_AP=average_precision_score(onehot,scores,average=None).tolist())

if __name__=='__main__':
    completed=read(DATA/'run/completed.json'); protocol=read(OUT/'protocol.json')
    assert completed['state']=='completed' and completed['iterations_each']==1470
    assert not (DATA/'run/failed.json').exists()
    for phase in ['prepare','run']: assert (DATA/f'logs/{phase}.exit').read_text().strip()=='0'
    for key in ['source_inputs_unchanged','cache_unchanged','images_unchanged','frozen_base_unchanged','no_Test','server_kept_on']:
        assert completed[key] is True,key
    base=np.load(DATA/'prepare/baseline_validation.npz',allow_pickle=False)
    historical=np.load(OUT.parent/'fusion_gradient_preparation_20261021/baseline_validation.npz',allow_pickle=False)
    for k in ['ids','labels','scores']:assert np.array_equal(base[k],historical[k]),k
    baseline=metrics(base['scores'],base['labels'])
    assert np.bincount(base['labels'],minlength=4).tolist()==[20,20,20,19]
    for k in ['mAP','mAUC','mS2']:assert abs(baseline[k]-protocol['baseline'][k])<1e-12
    rows={}
    for arm in ['plain','demo']:
        rows[arm]=[]
        for step in range(0,1471,147):
            a=np.load(DATA/f'run/{arm}/validation_step{step:04d}.npz',allow_pickle=False)
            assert np.array_equal(a['ids'],base['ids']) and np.array_equal(a['labels'],base['labels'])
            m=metrics(a['scores'],a['labels']);j=read(DATA/f'run/{arm}/validation_step{step:04d}.json')
            assert j['iteration']==step
            for k,v in m.items():assert np.allclose(v,j['metrics'][k],rtol=0,atol=1e-12),(arm,step,k)
            rows[arm].append({'iteration':step,'metrics':m,'head_state_sha256':j['head_state_sha256']})
        best=max(rows[arm],key=lambda r:r['metrics']['mAP'])
        assert best['iteration']==completed['arms'][arm]['best']['iteration']
        for kind in ['best','final']:
            file=DATA/f'run/{arm}/{kind}_head.pt';payload=torch.load(file,map_location='cpu',weights_only=True)
            row=best if kind=='best' else rows[arm][-1]
            assert sha(file)==completed['arms'][arm][f'{kind}_checkpoint_sha256']
            assert payload['iteration']==row['iteration'] and payload['arm']==arm
            assert all(torch.isfinite(t).all() for t in payload['state_dict'].values())
            assert state_hash(payload['state_dict'])==row['head_state_sha256']
    trace=[json.loads(s) for s in (DATA/'run/paired_training.jsonl').read_text().splitlines()]
    assert len(trace)==1470
    rng=torch.Generator().manual_seed(0)
    # Compact metadata downloaded; no token cache or original model transfer.
    meta=torch.load(DATA/'cache/metadata.pt',map_location='cpu',weights_only=True)
    balanced=meta['balanced_index'];perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
    assert torch.bincount(meta['train']['labels'][balanced],minlength=4).tolist()==[292]*4
    for step,row in enumerate(trace,1):
        if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
        ix=perm[cursor:cursor+8];cursor+=8
        assert row['iteration']==step and row['indices']==ix.tolist() and row['same_input_tensor_for_both_heads']
        assert row['labels']==meta['train']['labels'][ix].tolist()
        assert row['ordered_row_sha256']==hashlib.sha256(''.join(meta['train']['row_sha256'][i] for i in ix.tolist()).encode()).hexdigest()
        lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/1323))
        assert abs(row['lr']-lr)<1e-15 and all(np.isfinite(v) for v in row['CE'].values())
        if step==1 or step%147==0:assert len(row['actual_full_input_sha256'])==64
    best={a:max(rows[a],key=lambda r:r['metrics']['mAP']) for a in rows}
    d=best['demo']['metrics'];c=best['plain']['metrics'];tol=1e-10
    accepted=d['mAP']>baseline['mAP']+tol and d['mS2']>=baseline['mS2']-tol and d['mAP']>c['mAP']+tol and d['mS2']>=c['mS2']-tol
    assert accepted==completed['accepted']
    result={'state':'passed','baseline':baseline,'best':best,'final':{a:rows[a][-1] for a in rows},'accepted':accepted,
        'all_22_validation_points_independently_recomputed':True,'common_1470_batch_schedule_verified':True,
        'small_checkpoint_hashes_and_states_verified':True,'same_step_demo_minus_plain_pp':[
        {'iteration':d['iteration'],**{k:100*(d['metrics'][k]-c['metrics'][k]) for k in ['mAP','mAUC','mS2']}} for d,c in zip(rows['demo'],rows['plain'])]}
    (OUT/'independent_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
