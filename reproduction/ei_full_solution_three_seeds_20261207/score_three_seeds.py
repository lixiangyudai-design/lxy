"""Complete the fixed EI versus full-method comparison from verified seeded exports."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

if Path(sys.executable).parent == Path('D:/anaconda3'):
    sys.path.append('D:/python/Lib/site-packages')

import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
historic=R/'ei_final_three_module_factorial_20261207'
sys.path.insert(0,str(historic))
import run_factorial as final


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def branch_for_readout(pack):
    switched=pack['m1_switched']
    branch={name:pack[name] for name in ('counts','offsets')}
    for key in ('single','f','mean_oct','g','slice_scores'):
        mask=np.repeat(switched,pack['counts']) if key=='slice_scores' else switched
        values=pack['base_'+key]
        expanded=mask.reshape((len(mask),)+(1,)*(values.ndim-1))
        branch[key]=np.where(expanded,pack['rank_'+key],values)
    np.testing.assert_array_equal(branch['single'],pack['m1_single'])
    return branch


def case_roi(pack,needed,provenance):
    # Scores depend only on the OCT slices and the frozen regional branch.
    from formal_region_and_score import encode, segment
    index=np.flatnonzero(needed)
    scores=np.zeros((len(needed),4))
    present=np.zeros(len(needed),dtype=bool)
    if len(index):
        paths,offsets=final.slices_for(pack['ids'][index])
        assert np.array_equal(np.diff(offsets),pack['counts'][index])
        files=final.files_for(paths)
        boxes,_=segment(files)
        scores[index],present[index],_=encode(files,boxes,offsets,provenance)
    return scores,present


def run(inputs,out):
    plan=read(historic/'locked_protocol.json')
    final.validate_locked_sources(plan)
    profiles={role:(pack,extra,roi) for role,pack,extra,_ref,roi in final.input_panels(plan)}
    archive=read(historic/'execution_receipt.json')
    for file in ('metrics.csv','per_record.csv'):
        assert sha(historic/file)==archive['outputs'][file]
    with (historic/'metrics.csv').open(encoding='utf-8-sig') as f:
        source_rows=list(csv.DictReader(f))
    with (historic/'per_record.csv').open(encoding='utf-8-sig') as f:
        source_predictions=list(csv.DictReader(f))
    groups=('000','111')
    fields=('correct',*final.SEVEN)
    paired=[]
    predictions=[]
    seed_exports={}
    for seed in (1,2):
        folder=inputs/f'seed{seed}'
        digests=read(folder/'export_completed.json')
        seed_exports[seed]={}
        for role,(source,external,roi) in profiles.items():
            f=folder/f'{role}.npz'
            assert sha(f)==digests[f.name]
            with np.load(f,allow_pickle=False) as data:
                pack=dict(data)
            for key in ('ids','labels','counts','offsets'):
                np.testing.assert_array_equal(pack[key],source[key])
            branch=branch_for_readout(pack)
            base,_=final.rebuild_base(branch)
            mixed=final.mix(base.astype(np.float64),external,.48)
            needed=final.wet_to_pcv(base,mixed)
            seed_exports[seed][role]=(pack,base,mixed,needed)

    out.mkdir(parents=True,exist_ok=False)
    for role,(source,_external,roi) in profiles.items():
        reference=final.common.branch(source,True)
        rebuilt=branch_for_readout(source)
        for key in rebuilt:
            np.testing.assert_array_equal(reference[key],rebuilt[key])
        for arm in groups:
            row=next(r for r in source_rows if r['cohort']==role and r['combination']==arm)
            paired.append(dict(seed=0,cohort=role,arm=arm,N=int(row['N']),
                               **{k:int(row[k]) if k=='correct' else float(row[k]) for k in fields}))
            for r in source_predictions:
                if r['cohort']==role and r['combination']==arm:
                    predictions.append(dict(seed=0,cohort=role,arm=arm,record_id=r['record_id'],
                        truth=r['truth'],predicted=r['predicted'],**{label:r[label] for label in final.CLASSES}))
        if roi is None:
            union=np.logical_or.reduce([seed_exports[s][role][3] for s in seed_exports])
            logits,present=case_roi(source,union,plan['provenance'])
            with (out/'frozen_region_three_seed.npz').open('xb') as file:
                np.savez_compressed(file,ids=source['ids'],requested=union,scores=logits,with_box=present)
        else:
            logits,present=roi['scores'],roi['with_box']
        for seed in (1,2):
            pack,base,mixed,needed=seed_exports[seed][role]
            revised,guard,veto=final.apply_final(base.astype(np.float64),mixed,logits,present)
            z0=pack['plain_single']
            y=pack['labels']
            for arm, scores in [('000',z0),('111',revised)]:
                row,_,_=final.common.outcomes(role,arm,scores,y,z0)
                paired.append(dict(seed=seed,cohort=role,arm=arm,N=int(row['N']),**{k:row[k] for k in fields}))
                for i,rid in enumerate(pack['ids']):
                    predictions.append(dict(seed=seed,cohort=role,arm=arm,record_id=rid,
                        truth=final.CLASSES[y[i]],predicted=final.CLASSES[scores[i].argmax()],
                        **dict(zip(final.CLASSES,map(float,scores[i])))))
            print(f'{role}, seed {seed}: EI={int((z0.argmax(1)==y).sum())}, full={int((revised.argmax(1)==y).sum())}, '
                  f'wet_to_pcv={int(needed.sum())}, guarded={int(guard.sum())}, region_veto={int(veto.sum())}',flush=True)
    table=[]
    differences=[]
    for role in profiles:
        rows={(r['arm'],r['seed']):r for r in paired if r['cohort']==role}
        for name in fields:
            for arm in groups:
                values=[rows[arm,s][name] for s in (0,1,2)]
                table.append(dict(cohort=role,arm=arm,metric=name,seed0=values[0],seed1=values[1],seed2=values[2],
                                  mean=statistics.mean(values),sd=statistics.stdev(values)))
            values=[rows['111',s][name]-rows['000',s][name] for s in (0,1,2)]
            differences.append(dict(cohort=role,metric=name,seed0=values[0],seed1=values[1],seed2=values[2],
                                    mean=statistics.mean(values),sd=statistics.stdev(values)))
    assert len(paired)==12 and len(predictions)==12*79
    write_csv(out/'per_seed_metrics.csv',paired)
    write_csv(out/'three_seed_summary.csv',table)
    write_csv(out/'paired_differences.csv',differences)
    write_csv(out/'per_record_predictions.csv',predictions)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
