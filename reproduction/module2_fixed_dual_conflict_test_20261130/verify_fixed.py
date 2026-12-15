"""Replay the locked two-slice fallback on the original dev and formal Test caches."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
MATRIX=REPRO/'ei_improved_three_module_factorial_20261130'
PILOT=REPRO/'module2_diff01_pilot_20261130'
M1=REPRO/'msra_extra_oct_selector_formal_20261128'
sys.path.insert(0,str(MATRIX))
import score_matrix as common
from median_readout import CenteredMedianEvidence

SOURCES={}
def pin(path, digest=None):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest is None or actual==digest,str(path)
    SOURCES[str(path.relative_to(REPRO.parent))]=actual
    return path

def read(path, digest=None):
    return json.loads(pin(path,digest).read_text(encoding='utf-8-sig'))

def arrays(path,digest):
    with np.load(pin(path,digest),allow_pickle=False) as z:
        return dict(z)

def table(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    protocol=read(HERE/'protocol.json')
    pilot=read(PILOT/'receipt.json',protocol['pilot_receipt_sha256'])
    pin(PILOT/'protocol.json',pilot['fit_protocol_sha256'])
    mplan=read(MATRIX/'matrix_protocol.json')
    m1plan=read(M1/'test_protocol.json',mplan['module1_protocol_SHA256'])
    remote=MATRIX/'verified_remote'
    seals=read(remote/'SHA256.json')
    export=read(remote/'completed.json',seals['completed.json'])
    assert export['optimizer_updates']==0 and export['model_state_unchanged'] and export['dev_module1_exact']
    assert set(export['exports'])=={'development79','formal_test79'}
    pin(MATRIX/'score_matrix.py')
    pin(REPRO/'ei_dsmil_patch_interface_20261108/median_readout.py')
    pin(REPRO/'ei_formal_Test_fixed8_20261116/single_label_metrics.py')
    official_source=read(M1/'verified_remote/completed.json')
    official_m1=arrays(M1/'verified_remote/test_outputs.npz',official_source['output_SHA256'])
    overall,classes,records=[],[],[]
    splits={}
    rosters={}
    for split,key in [('development79','val'),('formal_test79','test')]:
        cache=remote/(split+'.npz')
        digest=seals[cache.name]
        assert digest==export['exports'][split]['SHA256']==protocol['data_sha256'][cache.name]
        data=arrays(cache,digest)
        roster=pin(REPRO.parent/f'datasplit/mmc-amd_{key}/anno.txt',m1plan['annotation_SHA256'][key])
        reference=[line.rsplit('\t',1) for line in roster.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        assert len(reference)==len(set(data['ids']))==79
        assert data['ids'].tolist()==[i for i,_ in reference]
        truth=data['labels']
        assert [common.CLASS_NAMES[i] for i in truth]==[y for _,y in reference]
        rosters[split]=set(data['ids'])
        if key=='test':
            for i,j in [('ids','ids'),('labels','labels'),('counts','counts'),('selector','m1_single'),('switched','m1_switched')]:
                assert np.array_equal(official_m1[i],data[j]),i
        b=common.branch(data,True)
        v=torch.from_numpy
        bags=[v(b['slice_scores'][i:j]) for i,j in zip(b['offsets'][:-1],b['offsets'][1:])]
        with torch.inference_mode():
            median=CenteredMedianEvidence()(v(b['mean_oct']),bags)
            aggregate=(torch.stack((v(b['f']),median),dim=1)*v(b['g']).unsqueeze(-1)).sum(1).numpy()
        m1=b['single']
        a=m1.argmax(1)
        old=aggregate.argmax(1)
        slice_labels=[bag.argmax(1).tolist() for bag in bags]
        conflicting=np.array([sorted(values)==[2,3] for values in slice_labels])
        pair_disagreement=(a!=old)&np.isin(a,[2,3])&np.isin(old,[2,3])
        active=conflicting & pair_disagreement
        result=np.where(active[:,None],m1,aggregate)
        assert np.array_equal(result[~active],aggregate[~active])
        assert np.array_equal(result[active],m1[active])
        assert np.array_equal(result.argmax(1)!=old,active)
        hit=old==truth
        after=result.argmax(1)==truth
        if key=='val':
            ref=next(r for r in pilot['results'] if r['variant']=='always_revert_on_conflict')
            m=common.evaluate(result,truth)['metrics']['softmax']
            assert ref['correct']==int(after.sum()) and int(active.sum())==pilot['dev_eligible']
            assert all(ref[k]==m[j] for k,j in [('mAP','mAP'),('mAUC','mAUC'),('Macro_F1','F1')])
            with pin(PILOT/'development_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
                previously=list(csv.DictReader(f))
            assert data['ids'].tolist()==[r['record_id'] for r in previously]
            assert active.tolist()==[r['eligible']=='True' for r in previously]
        for name,z in [('same_chain_original_EI',data['plain_single']),('improved_module1',m1),
                       ('original_module2_aggregation',aggregate),('module2_fixed_fallback',result)]:
            row,pcs,_=common.outcomes(split,'110',z,truth,data['plain_single'])
            for q in [row,*pcs]:
                q.pop('combination')
                q['method']=name
            for field in ('M1','M2','M3'):
                row.pop(field)
            good=z.argmax(1)==truth
            row.update(repaired_vs_aggregation=int((~hit&good).sum()),new_errors_vs_aggregation=int((hit&~good).sum()))
            overall.append(row)
            classes.extend(pcs)
        for i,rid in enumerate(data['ids']):
            name=common.CLASS_NAMES
            records.append(dict(split=split,record_id=rid,truth=name[truth[i]],oct_count=int(data['counts'][i]),
                module1_path='rank_adapter' if data['m1_switched'][i] else 'base_adapter',
                slice_predictions='|'.join(name[k] for k in slice_labels[i]),
                dual_PCv_wet_conflict=bool(conflicting[i]),case_level_disagreement=bool(pair_disagreement[i]),
                triggered=bool(active[i]),m1_prediction=name[a[i]],aggregate_prediction=name[old[i]],
                fallback_prediction=name[result[i].argmax()],repaired=bool(~hit[i]&after[i]),new_error=bool(hit[i]&~after[i]),
                **{prefix+'_'+name[k]+'_logit':float(s[i,k]) for prefix,s in
                   [('module1',m1),('aggregate',aggregate),('fallback',result)] for k in range(4)}))
        splits[split]=dict(records=len(truth),dual_OCT=int((data['counts']==2).sum()),
                           dual_PCV_wet_slice_conflict=int(conflicting.sum()),
                           dual_whole_case_PCV_wet_disagreement=int((pair_disagreement&(data['counts']==2)).sum()),
                           triggers=int(active.sum()),corrections=int((~hit&after).sum()),
                           new_errors=int((hit&~after).sum()),logits_equal_aggregate=bool(np.array_equal(result,aggregate)))
    assert rosters['development79'].isdisjoint(rosters['formal_test79'])
    assert len(records)==158 and len(classes)==32 and len(overall)==8
    table('overall_metrics.csv',overall)
    table('per_class_metrics.csv',classes)
    table('per_record.csv',records)
    with (HERE/'receipt.json').open('x',encoding='utf-8') as f:
        json.dump(dict(splits=splits,metrics=overall,inputs_sha256=SOURCES,fit_updates=0,forward_calls=0,
                       test_previously_used=True,patient_independence='UNKNOWN',diff01_head_enabled=False),
                  f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(splits,ensure_ascii=False))
    for r in overall:
        print(r['split'],r['method'],r['correct'],*(f'{r[k]*100:.4f}' for k in ('Macro_F1','mAP','mAUC','mS2')))

if __name__=='__main__':
    main()

