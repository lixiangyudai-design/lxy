"""Run the two eight-arm factorial comparisons with the final solution held fixed."""

import argparse
from pathlib import Path
import sys
from time import monotonic

import numpy as np


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
M3_FORMAL = REPRO / 'module3_retfiner_region_formal_test79_20261207'
M3_PROTECTED = REPRO / 'module3_retfiner_pcv_protection_formal_replay_20261207'
RETFINER = REPRO / 'module3_retfiner_urfound_20261207'
sys.path.insert(0, str(M3_FORMAL))
from formal_retfiner import (CLASSES, MATRIX, ROI_DEV, SEVEN, baseline, common, digest, files_for,
                            mix, read_csv, rebuild_base, slices_for, write_csv, write_json)


def validate_locked_sources(plan):
    sha = plan['provenance']
    common.pin(ROI_DEV/'score_development.py', sha['score_development_source'])
    common.pin(MATRIX/'score_matrix.py', sha['score_matrix_source'])
    common.pin(M3_FORMAL/'formal_region_and_score.py', sha['region_inference_source'])
    common.pin(RETFINER/'pcv_preservation_protocol.json', sha['pcv_protection_rule'])
    fit = common.read(RETFINER/'correction_sealed_fit.json', sha['sealed_fit'])
    assert fit['chosen']['weight'] == plan['retfiner_weight'] == .48
    assert fit['evaluation_labels_used_to_select'] is False


def input_panels(plan):
    sha = plan['provenance']
    dev = common.arrays(MATRIX/'verified_remote/development79.npz', sha['development_cache'])
    dev_rows = [row for row in read_csv(common.pin(RETFINER/'validation_per_record.csv',sha['dev_retfiner_scores']))
                if row['cohort']=='current_development79']
    np.testing.assert_array_equal(dev['ids'],[row['id'] for row in dev_rows])
    np.testing.assert_array_equal(dev['labels'],[CLASSES.index(row['truth']) for row in dev_rows])
    dev_anno = REPRO.parent/'datasplit/mmc-amd_val/anno.txt'
    common.pin(dev_anno,'f34aa5057fde07eada00489b521b400e15e83e8368ec81e777e21b28d376bc37')
    pairs = [line.rsplit('\t',1) for line in dev_anno.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    np.testing.assert_array_equal(dev['ids'],[rid for rid,_ in pairs])
    np.testing.assert_array_equal(dev['labels'],[CLASSES.index(y) for _,y in pairs])
    region = common.arrays(ROI_DEV/'development79_ped_logits.npz',sha['dev_roi_scores'])
    np.testing.assert_array_equal(dev['ids'],region['ids'])
    np.testing.assert_array_equal(dev['offsets'],region['offsets'])
    np.testing.assert_array_equal(region['paths'],slices_for(dev['ids'])[0])
    dev_extra = np.array([[float(row[f'RetFiner_readout_{c}']) for c in CLASSES] for row in dev_rows])
    dev_base = np.array([[float(row[f'M1_M2_{c}']) for c in CLASSES] for row in dev_rows])
    original = common.read(M3_FORMAL/'protocol.json')
    assert original['archived_cache_sha256'] == sha['test_cache']
    test, ei, test_base = baseline(original)
    cached = common.arrays(M3_FORMAL/'frozen_proposals.npz',sha['test_retfiner_scores'])
    for k in ('ids','labels','offsets'):
        np.testing.assert_array_equal(test[k],cached[k])
    np.testing.assert_array_equal(cached['paths'],slices_for(test['ids'])[0])
    np.testing.assert_array_equal(cached['original'],ei)
    np.testing.assert_array_equal(cached['base'],test_base)
    return [('development79',dev,dev_extra,dev_base,region),('formal_test79',test,cached['retfiner'],test_base,None)]


def cpu_scores(pack, extra, expected_base, plan):
    without_m3, mixed = {}, {}
    for use_m1 in (False,True):
        branch = common.branch(pack,use_m1)
        aggregated, _ = rebuild_base(branch)
        for use_m2, logits in [(False,branch['single']),(True,aggregated)]:
            prefix = f'{int(use_m1)}{int(use_m2)}'
            without_m3[prefix] = logits.astype(np.float64)
            mixed[prefix] = mix(without_m3[prefix],extra,plan['retfiner_weight'])
    np.testing.assert_array_equal(without_m3['11'],expected_base)
    np.testing.assert_array_equal(without_m3['00'],pack['plain_single'])
    np.testing.assert_array_equal(without_m3['10'],pack['m1_single'])
    return without_m3, mixed


def wet_to_pcv(base, mixed):
    return (base.argmax(1)==3) & (mixed.argmax(1)==2)


def test_regions(pack, needed, sha):
    from formal_region_and_score import encode, segment
    logits = np.zeros((len(needed),4))
    present = np.zeros(len(needed),dtype=bool)
    receipt = dict(records=int(needed.sum()),slices=0,segmentation=None,mirage_state=None)
    if needed.any():
        paths, offsets = slices_for(pack['ids'][needed])
        np.testing.assert_array_equal(np.diff(offsets),pack['counts'][needed])
        files=files_for(paths)
        boxes, segmentation=segment(files)
        values, exists, state=encode(files,boxes,offsets,sha)
        logits[needed],present[needed] = values,exists
        write_json(HERE/'formal_region_boxes.json',[dict(oct_path=path,**row) for path,row in zip(paths,boxes)])
        receipt.update(slices=len(paths),segmentation=segmentation,mirage_state=state)
    return logits,present,receipt


def apply_final(base, mixed, roi, available):
    pcv_guard=(base.argmax(1)==2)&(mixed.argmax(1)==3)
    region_veto=wet_to_pcv(base,mixed)&(~available | (roi[:,2]<=roi[:,3]))
    veto=pcv_guard|region_veto
    out=np.where(veto[:,None],base,mixed)
    np.testing.assert_array_equal(out[veto],base[veto])
    return out,pcv_guard,region_veto


def check_full_solution(role, pack, all_scores, plan):
    ids = pack['ids']
    sha = plan['provenance']
    if role == 'formal_test79':
        records=read_csv(common.pin(M3_PROTECTED/'per_record.csv',sha['test_protected_scores']))
        np.testing.assert_array_equal(ids,[row['record_id'] for row in records])
        for code,arm in [('110','M1_M2'),('111','M1_M2_RetFiner_PCV_protection')]:
            exact = np.array([[float(row[f'{arm}_{label}_logit']) for label in CLASSES] for row in records])
            np.testing.assert_array_equal(all_scores[code],exact)
        assert int((all_scores['111'].argmax(1)==pack['labels']).sum())==70
    else:
        records=[row for row in read_csv(common.pin(RETFINER/'roi_confirmation_final_scores.csv',sha['dev_roi_final_scores'])) if row['cohort']=='current_development79']
        np.testing.assert_array_equal(ids,[row['record_id'] for row in records])
        previous=np.array([[float(row[label]) for label in CLASSES] for row in records])
        baseline=all_scores['110']
        old_veto=(baseline.argmax(1)==2)&(previous.argmax(1)==3)
        np.testing.assert_array_equal(all_scores['111'],np.where(old_veto[:,None],baseline,previous))
        known=next(row for row in read_csv(common.pin(RETFINER/'pcv_preservation_metrics.csv',sha['dev_protected_metrics']))
                   if row['cohort']=='current_development79' and row['arm']=='protect_pcv_to_wet')
        values,_,_=common.outcomes(role,'111',all_scores['111'],pack['labels'],baseline)
        assert values['correct']==int(known['correct'])==72
        assert all(abs(values[k]-float(known[k]))<1e-12 for k in SEVEN)


def report_panel(role, pack, scores, guards, plan):
    rows, classes, details, effects = [], [], [], []
    truth=pack['labels']
    initial=scores['000']
    for code in plan['combinations']:
        z=scores[code]
        data, per_class, _ = common.outcomes(role,code,z,truth,initial)
        a,b=guards.get(code,(np.zeros(len(truth),dtype=bool),)*2)
        rows.append(dict(cohort=role,combination=code,**{k:data[k] for k in ('N','correct',*SEVEN,'PCV_recall','wet_recall',
            'PCV_to_wet','wet_to_PCV')}, repaired_vs_EI=data['repaired_vs_EI'],new_errors_vs_EI=data['new_errors_vs_EI'],
            pcv_guard_count=int(a.sum()),roi_veto_count=int(b.sum())))
        classes.extend(per_class)
        details.extend(dict(cohort=role,combination=code,record_id=rid,truth=CLASSES[truth[i]],predicted=CLASSES[z[i].argmax()],
            pcv_guard=bool(a[i]),roi_veto=bool(b[i]),**{label:float(z[i,j]) for j,label in enumerate(CLASSES)})
            for i,rid in enumerate(pack['ids']))
    indexed={row['combination']:row for row in rows}
    for i in range(3):
        for before in (key for key in plan['combinations'] if key[i]=='0'):
            after=before[:i]+'1'+before[i+1:]
            a,b=(scores[key].argmax(1)==truth for key in (before,after))
            effects.append(dict(cohort=role,module=f'M{i+1}',without=before,with_module=after,
                repaired=int((~a&b).sum()),harmed=int((a&~b).sum()),correct_net=int(b.sum()-a.sum()),
                **{k+'_delta_pp':100*(indexed[after][k]-indexed[before][k]) for k in SEVEN}))
    return rows,classes,details,effects


def main(preflight=False):
    start=monotonic()
    plan=common.read(HERE/'locked_protocol.json')
    validate_locked_sources(plan)
    panels=input_panels(plan)
    metrics,classes,details,effects=[],[],[],[]
    receipts={}
    for role,pack,extra,expected,roi in panels:
        upstream, blends=cpu_scores(pack,extra,expected,plan)
        need=np.logical_or.reduce([wet_to_pcv(upstream[k],z) for k,z in blends.items()])
        print(f'{role}: {int(need.sum())} records need wet-AMD-to-PCV regional evidence',flush=True)
        if preflight:
            continue
        region,present,roi_receipt=(test_regions(pack,need,plan['provenance']) if roi is None else
                                   (roi['scores'],roi['with_box'],dict(cache_reused=True,records=int(need.sum()))))
        results={prefix+'0':z for prefix,z in upstream.items()}
        guards={}
        for prefix, base in upstream.items():
            out,a,b=apply_final(base,blends[prefix],region,present)
            results[prefix+'1']=out
            guards[prefix+'1']=(a,b)
        check_full_solution(role, pack, results, plan)
        a,b,c,d=report_panel(role,pack,results,guards,plan)
        metrics.extend(a); classes.extend(b); details.extend(c); effects.extend(d)
        receipts[role]=roi_receipt
    if preflight:
        return
    for filename,rows in [('metrics.csv',metrics),('per_class_and_confusion.csv',classes),('per_record.csv',details),('module_effects.csv',effects)]:
        write_csv(HERE/filename,rows)
    write_json(HERE/'execution_receipt.json',dict(model_updates=0,test_scope='post hoc',full_preserved_exact=True,
        elapsed_seconds=monotonic()-start,regional=receipts,inputs=common.HASHES,
        outputs={name:digest(HERE/name) for name in ('metrics.csv','per_record.csv','per_class_and_confusion.csv','module_effects.csv')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    main(parser.parse_args().preflight)
