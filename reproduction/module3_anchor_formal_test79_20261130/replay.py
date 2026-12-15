"""Prepare current candidates without labels and replay only the inherited anchor rule."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
MATRIX = REPRO/'ei_improved_three_module_factorial_20261130'
sys.path.insert(0,str(MATRIX))
import score_matrix as shared
from median_readout import CenteredMedianEvidence


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(filename, rows):
    with (HERE/filename).open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs():
    p = json.loads((HERE/'protocol.json').read_text())
    previous = REPRO/'module3_anchor_current_dev79_20261130/protocol.json'
    assert sha(previous)==p['inherited_rule_SHA256']
    assert sha(MATRIX/'score_matrix.py')=='70305190c64a70e675fd2dc06deb143b43d5d8f69af8b4b09116dae1e2c2e0b7'
    frozen = shared.arrays(HERE/'formal_reference.npz',p['formal_reference_SHA256'])
    history_file = REPRO/'ei_current_m12_previous_m3_20261130/per_record.csv'
    assert sha(history_file)==p['archived_frozen_scores_SHA256']
    with history_file.open(encoding='utf-8-sig',newline='') as f:
        history = [row for row in csv.DictReader(f) if row['split']=='formal_test79']
    assert [r['record_id'] for r in history]==frozen['ids'].tolist()
    assert [r['truth'] for r in history]==[shared.CLASS_NAMES[i] for i in frozen['labels']]
    archived_m2 = np.array([[float(r[f'current_M1_M2_{k}_logit']) for k in shared.CLASS_NAMES] for r in history])
    archived_m3 = np.array([[float(r[f'current_M1_M2_previous_M3_{k}_logit']) for k in shared.CLASS_NAMES] for r in history])
    b = shared.branch(frozen,True)
    q = torch.from_numpy
    slices = [q(b['slice_scores'][a:c]) for a,c in zip(b['offsets'][:-1],b['offsets'][1:])]
    with torch.inference_mode():
        oct_mean = q(b['mean_oct'])
        oct_adjusted = CenteredMedianEvidence()(oct_mean,slices)
        g = q(b['g']).unsqueeze(-1)
        cf = q(b['f'])
        agg = (torch.stack((cf,oct_adjusted),1)*g).sum(1).numpy()
        mean = (torch.stack((cf,oct_mean),1)*g).sum(1).numpy()
    m2 = np.where((b['counts']==3)[:,None],mean,agg)
    assert np.array_equal(m2,archived_m2)
    incumbent = m2.argmax(1)
    commit = incumbent != agg.argmax(1)
    _, params = shared.verify_sources()
    proposed = shared.candidate(b,m2,params)[0]['flip_only']
    _, confirmed = shared.confirm_oct_flip(m2,proposed,b['slice_scores'],b['offsets'])
    old, applied = shared.guarded_writeback(m2,proposed,confirmed,commit)
    assert int(applied.sum())==2 and int(commit.sum())==1 and int((incumbent!=proposed.argmax(1)).sum())==6
    assert int((incumbent==frozen['labels']).sum())==68 and int((old.argmax(1)==frozen['labels']).sum())==67
    assert np.array_equal(old,archived_m3)
    eligible = []
    for i,src in enumerate(incumbent):
        if src in (2,3) and b['counts'][i]>=2 and not commit[i] and old[i].argmax()==src:
            dst=5-src
            lo,hi=b['offsets'][i:i+2]
            if proposed[i].argmax()!=dst and np.any(b['slice_scores'][lo:hi].argmax(1)==dst):
                eligible.append(dict(record_id=str(frozen['ids'][i]),incumbent=int(src),target=int(dst)))
    return frozen,m2,old,eligible


def score(frozen,m2,old,eligible):
    dest = HERE/'verified_remote'
    if eligible:
        receipt = json.loads((dest/'completed.json').read_text())
        anchor = shared.arrays(dest/'anchor_scores.npz',receipt['output_SHA256'])
        assert receipt['original_logits_exact'] and receipt['training_updates']==0 and receipt['formal_test_read'] is True
        assert set(anchor['ids'])=={r['record_id'] for r in eligible}
        scores = dict(zip(anchor['ids'],anchor['OCT_first']))
    else:
        scores = {}
    records = {r:i for i,r in enumerate(frozen['ids'])}
    labels = frozen['labels']
    rewrite = old.copy()
    cases = []
    for row in eligible:
        rid,src,dst = map(row.get,('record_id','incumbent','target'))
        i = records[rid]
        assert old[i].argmax()==src
        applied = scores[rid].argmax()==dst
        if applied:
            rewrite[i,[src,dst]]=old[i,[dst,src]]
            assert rewrite[i].argmax()==dst
        cases.append(dict(record_id=rid,truth=shared.CLASS_NAMES[labels[i]],
                          original=shared.CLASS_NAMES[src],target=shared.CLASS_NAMES[dst],
                          first_stage=shared.CLASS_NAMES[scores[rid].argmax()],applied=bool(applied),
                          corrected=bool(applied and labels[i]==dst),harmed=bool(applied and labels[i]==src)))
    assert np.array_equal(rewrite[:,:2],old[:,:2])
    assert np.array_equal(np.sort(rewrite,axis=1),np.sort(old,axis=1))
    ok_old = old.argmax(1)==labels
    metrics, per_class = [], []
    for name,z in [('modules1_2',m2),('old_module3',old),('anchor_confirmation',rewrite)]:
        m = shared.evaluate(z,labels)['metrics']['softmax']
        ok = z.argmax(1)==labels
        metrics.append(dict(variant=name,N=len(labels),correct=int(ok.sum()),fixed_vs_old=int((ok&~ok_old).sum()),
                            harmed_vs_old=int((~ok&ok_old).sum()),
                            **{k:m[k] for k in ('accuracy','Precision','Recall','F1','mAP','mAUC','mS2')}))
        for c,k in enumerate(shared.CLASS_NAMES):
            per_class.append(dict(variant=name,cls=k,support=int((labels==c).sum()),correct=int((ok&(labels==c)).sum()),
                                  recall=m['recall'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],
                                  **{f'pred_{name}':v for name,v in zip(shared.CLASS_NAMES,m['confusion_matrix'][c])}))
    table('metrics.csv',metrics)
    table('per_class.csv',per_class)
    if cases:
        table('candidate_changes.csv',cases)
    with (HERE/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,ids=frozen['ids'],labels=labels,modules1_2=m2,old_module3=old,anchor_confirmation=rewrite)
    print(json.dumps(metrics))


if __name__=='__main__':
    frozen,m2,old,eligible = inputs()
    if sys.argv[1]=='prepare':
        with (HERE/'candidates.json').open('x',encoding='utf-8') as f:
            json.dump(eligible,f,indent=2)
        print(json.dumps(dict(current_M1_M2_correct=68,old_M3_correct=67,candidates=len(eligible))))
    elif sys.argv[1]=='score':
        assert eligible==json.loads((HERE/'candidates.json').read_text())
        score(frozen,m2,old,eligible)
