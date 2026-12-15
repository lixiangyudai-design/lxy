"""Check a fixed agreement guard using the locked 610-chain development cache."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'ei_improved_three_module_factorial_20261130'
sys.path.insert(0,str(SOURCE))
import score_matrix as shared

def write(name,payload):
    with (HERE/name).open('x',encoding='utf-8') as out:
        json.dump(payload,out,indent=2,ensure_ascii=False)

def table(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8-sig'))
    manifest=shared.read(SOURCE/'matrix_protocol.json')
    settings=shared.read(shared.M2/'locked_protocol.json',manifest['module2_protocol_SHA256'])
    export=shared.read(SOURCE/'verified_remote/completed.json')
    cache=SOURCE/'verified_remote/development79.npz'
    pack=shared.arrays(cache,export['exports']['development79']['SHA256'])
    assert protocol['cache_sha256']==shared.HASHES[str(cache.relative_to(HERE.parents[1]))]
    assert export['model_state_unchanged'] and export['dev_module1_exact']
    head=shared.Module2ScoreReadout(shared.pin(shared.M2/'fixed_heads.json',settings['fixed_head_sha256'])).eval()
    b=shared.branch(pack,True)
    t=torch.from_numpy
    slices=[t(b['slice_scores'][i:j]) for i,j in zip(b['offsets'][:-1],b['offsets'][1:])]
    args=[t(b['f']),t(b['mean_oct']),slices,t(b['g'])]
    original=head(*args,enabled=False).numpy()
    candidate,trace=head(*args,diagnostics=True)
    proposed=candidate.numpy()
    assert np.array_equal(trace['original'].numpy(),original)
    assert np.array_equal(trace['committed'].numpy(),original.argmax(1)!=proposed.argmax(1))
    n=len(original)
    truth=pack['labels']
    assert n==len(set(pack['ids']))==79
    alone=pack['m1_single']
    base_pred=original.argmax(1)
    oct_pred=[s.argmax(1).numpy() for s in slices]
    agrees=np.array([len(o)==2 and np.all(o==base_pred[i]) for i,o in enumerate(oct_pred)])
    changed=trace['committed'].numpy()
    blocked=changed & agrees
    guarded=np.where(blocked[:,None],original,proposed)
    assert np.array_equal(guarded[~blocked],proposed[~blocked])
    assert np.array_equal(guarded[blocked],original[blocked])
    target=trace['proposed'].numpy()
    pair_error=target & (base_pred!=truth) & np.isin(truth,[2,3])
    true_support=np.array([bool(np.any(o==truth[i])) for i,o in enumerate(oct_pred)])
    rows=[]; summary=[]
    for key,s in [('improved_module1',alone),('original_module2_aggregation',original),
                  ('old_score_head',proposed),('old_score_head_with_agreement_guard',guarded)]:
        p=s.argmax(1)
        metric=shared.evaluate(s,truth)['metrics']['softmax']
        hit=p==truth
        ref=base_pred==truth
        summary.append(dict(condition=key,correct=int(hit.sum()),accuracy=metric['accuracy'],
            Macro_F1=metric['F1'],mAP=metric['mAP'],mAUC=metric['mAUC'],mS2=metric['mS2'],
            PCV_recall=metric['recall'][2],wet_recall=metric['recall'][3],
            repaired_vs_aggregation=int((~ref&hit).sum()),new_errors_vs_aggregation=int((ref&~hit).sum())))
    for i in range(n):
        names=shared.CLASS_NAMES
        rows.append(dict(record_id=pack['ids'][i],truth=names[truth[i]],slices=int(pack['counts'][i]),
             module1_switch=bool(pack['m1_switched'][i]),module1_pred=names[alone[i].argmax()],
             aggregation_pred=names[base_pred[i]],head_pred=names[proposed[i].argmax()],
             guarded_pred=names[guarded[i].argmax()],slice_pred='|'.join(names[j] for j in oct_pred[i]),
             eligible_existing_head=bool(target[i]),unanimous_original_aggregation=bool(agrees[i]),
             head_committed=bool(changed[i]),guard_blocked=bool(blocked[i]),
             pair_error=bool(pair_error[i]),has_OCT_support_for_true_class=bool(true_support[i])))
    table('overall_metrics.csv',summary)
    table('per_record.csv',rows)
    result=dict(records=n,eligible_head=int(target.sum()),eligible_pcv_wet_errors=int(pair_error.sum()),
        eligible_pcv_wet_errors_with_native_slice_support=int((pair_error&true_support).sum()),
        all_aggregation_wrong=int((base_pred!=truth).sum()),
        all_aggregation_wrong_with_native_slice_support=int(((base_pred!=truth)&true_support).sum()),
        old_head_commits=int(changed.sum()),guard_blocked=int(blocked.sum()),
        guarded_head_exactly_matches_aggregation=bool(np.array_equal(guarded,original)),
        test_read=False,train_updates=0,sources=shared.HASHES,metrics=summary)
    write('receipt.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    main()

