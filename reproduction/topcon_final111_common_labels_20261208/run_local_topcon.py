"""Score the three fixed TOPCON arms, retaining the original four-way probabilities."""
import csv
from pathlib import Path
import sys

if Path(sys.executable).parent == Path('D:/anaconda3'):
    sys.path.append('D:/python/Lib/site-packages')


import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

HERE=Path(__file__).resolve().parent
R=HERE.parent
LEGACY=R/'ei_legacy_three_module_topcon_external_20261123'
HISTORICAL=R/'ei_final_three_module_factorial_20261207'
sys.path[:0]=[str(HISTORICAL), str(R/'ei_full_solution_three_seeds_20261207')]
from score_three_seeds import branch_for_readout, final, read, sha
from formal_retfiner import retfiner_features

IMAGES=Path('D:/桌面文件/复现实验/数据集/topconmm_data')


def paths_and_offsets(records):
    root=IMAGES.resolve(strict=True)
    ordered=[sorted(r['oct']) for r in records]
    relative=[n for bag in ordered for n in bag]
    offsets=np.r_[0,np.cumsum([len(bag) for bag in ordered])]
    paths=[(root/n).resolve(strict=True) for n in relative]
    assert all(p.is_relative_to(root) and p.is_file() for p in paths)
    return relative,paths,offsets


def write_csv(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def read_panel(plan):
    cohort=LEGACY/'cohort.json'
    manifest=LEGACY/'image_manifest.json'
    assert sha(cohort)==plan['cohort_SHA256']
    assert sha(manifest)==plan['manifest_SHA256']
    records=read(cohort)
    ids=np.asarray([r['cfp']+','+' '.join(r['oct']) for r in records])
    labels=np.asarray([plan['label_order'].index(r['truth']) for r in records])
    patients=np.asarray([r['patient'] for r in records])
    assert len(records)==len(set(ids))==plan['sample_n']
    assert len(set(patients))==plan['patients'] and set(labels)==set(plan['metric_classes'])
    return records,ids,labels,patients,read(manifest)


def extract_retfiner():
    plan=read(HERE/'protocol.json')
    records,ids,y,_patient,manifest=read_panel(plan)
    relative,files,offsets=paths_and_offsets(records)
    assert len(files)==plan['oct_n']
    for name,path in zip(relative,files,strict=True):
        assert path.stat().st_size==manifest[name]['bytes'] and sha(path)==manifest[name]['SHA256'],name
    provenance=read(HISTORICAL/'locked_protocol.json')
    assert provenance['provenance']==plan['final_provenance']
    final.validate_locked_sources(provenance)
    data,state=retfiner_features(plan['retfiner_rules'], files, offsets)
    head=final.common.arrays(final.RETFINER/'validation_readout.npz',plan['retfiner_rules']['retfiner_head_sha256'])
    assert tuple(head['classes'])==tuple(plan['label_order'])
    extra=((data-head['scaler_mean'])/head['scaler_scale'])@head['coef'].T+head['intercept']
    destination=HERE/'retfiner_external.npz'
    with destination.open('xb') as file:
        np.savez_compressed(file, ids=ids, labels=y, paths=np.asarray(relative), offsets=offsets, logits=extra)
    final.write_json(HERE/'retfiner_external_receipt.json',dict(SHA256=sha(destination),state=state,
        protocol_SHA256=sha(HERE/'protocol.json'),records=int(len(y)),slices=len(files),training_updates=0))
    print(f'{len(y)} TOPCON exams / {len(files)} OCT slices scored by frozen RetFiner',flush=True)


def metrics(z,y,classes,labels):
    pred=z.argmax(1)
    probability=softmax(z,axis=1)
    cm=confusion_matrix(y,pred,labels=np.arange(4))
    n=len(y)
    primary={}
    for cls in classes:
        positive=y==cls
        truth=int(cm[cls].sum())
        if not 0<truth<n:
            raise ValueError('Undefined class metric in requested panel')
        tp=int(cm[cls,cls])
        fp=int(cm[:,cls].sum())-tp
        recall=tp/truth
        precision=tp/(tp+fp) if tp+fp else 0.
        specificity=1-fp/(n-truth)
        primary[labels[cls]]=dict(N=truth,correct=tp,Precision=precision,Recall=recall,
           F1=2*precision*recall/(precision+recall) if precision+recall else 0.,
           AP=float(average_precision_score(positive,probability[:,cls])),AUC=float(roc_auc_score(positive,probability[:,cls])),
           S2=2*recall*specificity/(recall+specificity) if recall+specificity else 0.)
    assert cm[2].sum()==0
    mean=lambda key:float(np.mean([v[key] for v in primary.values()]))
    return dict(N=n,correct=int((pred==y).sum()),Accuracy=float((pred==y).mean()),
                Macro_Precision=mean('Precision'),Macro_Recall=mean('Recall'),Macro_F1=mean('F1'),
                mAP=mean('AP'),mAUC=mean('AUC'),mS2=mean('S2'),PCV_predictions=int(np.sum(pred==2))),primary,cm


def patient_interval(delta,patient,config):
    _,group=np.unique(patient,return_inverse=True)
    count=np.bincount(group)
    sums=np.bincount(group,weights=delta,minlength=len(count))
    rng=np.random.default_rng(config['seed'])
    values=rng.integers(0,len(count),size=(config['replicates'],len(count)))
    return np.quantile(sums[values].sum(1)/count[values].sum(1),[.025,.975])


def score():
    from formal_region_and_score import encode, segment
    plan=read(HERE/'protocol.json')
    records,ids,y,patient,manifest=read_panel(plan)
    roles=plan['label_order']
    protocol_sha=sha(HERE/'protocol.json')
    p=read(HERE/'upstream_receipt.json')
    q=read(HERE/'retfiner_external_receipt.json')
    assert p['frozen'] and q['training_updates']==0 and p['protocol_SHA256']==q['protocol_SHA256']==protocol_sha
    cache=final.common.arrays(HERE/'upstream.npz',p['SHA256'])
    ret=final.common.arrays(HERE/'retfiner_external.npz',q['SHA256'])
    for key in ('ids','labels','offsets'):
        np.testing.assert_array_equal(cache[key],ret[key])
    np.testing.assert_array_equal(cache['ids'],ids)
    np.testing.assert_array_equal(cache['labels'],y)
    base=cache['plain_single'].astype(np.float64)
    m12=final.rebuild_base(branch_for_readout(cache))[0].astype(np.float64)
    proposal=final.mix(m12,ret['logits'],plan['retfiner_weight'])
    flag=final.wet_to_pcv(m12,proposal)
    roi=np.zeros((len(y),4))
    present=np.zeros(len(y),dtype=bool)
    region_meta=[]
    if flag.any():
        subset=[r for r,b in zip(records,flag,strict=True) if b]
        rel,files,offsets=paths_and_offsets(subset)
        np.testing.assert_array_equal(np.diff(offsets),cache['counts'][flag])
        for name,path in zip(rel,files,strict=True):
            assert sha(path)==manifest[name]['SHA256'],name
        boxes,_=segment(files)
        roi[flag],present[flag],_=encode(files,boxes,offsets,plan['final_provenance'])
        region_meta=[dict(path=name,**info) for name,info in zip(rel,boxes,strict=True)]
    full,guard,veto=final.apply_final(m12,proposal,roi,present)
    table,classes,confusions,changes,detail=[],[],[],[],[]
    commands={'000':base,'110':m12,'111':full}
    totals={}
    for subgroup,mask in [('all',np.ones(len(y),dtype=bool)),('multi_OCT',cache['counts']>1),('single_OCT',cache['counts']==1)]:
        for arm,z in commands.items():
            row,per,cm=metrics(z[mask],y[mask],plan['metric_classes'],roles)
            if subgroup=='all':
                totals[arm]=row
            table.append(dict(subgroup=subgroup,arm=arm,**row))
            classes.extend(dict(subgroup=subgroup,arm=arm,label=key,**values) for key,values in per.items())
            confusions.extend(dict(subgroup=subgroup,arm=arm,truth=label,**dict(zip(roles,map(int,cv)))) for label,cv in zip(roles,cm,strict=True))
        for prior_arm,new_arm in [('000','111'),('110','111')]:
            before=commands[prior_arm][mask].argmax(1)==y[mask]
            after=commands[new_arm][mask].argmax(1)==y[mask]
            repaired=int((after&~before).sum())
            harmed=int((before&~after).sum())
            interval=patient_interval(after.astype(int)-before.astype(int),patient[mask],plan['bootstrap'])
            changes.append(dict(subgroup=subgroup,contrast=new_arm+'-'+prior_arm,repair=repaired,harm=harmed,
                delta_correct=repaired-harmed,delta_accuracy=(repaired-harmed)/len(after),ci95_low=interval[0],ci95_high=interval[1]))
    for i,r in enumerate(records):
        row=dict(record_id=ids[i],truth=roles[y[i]],patient=r['patient'],OCT_count=int(cache['counts'][i]),
                 M1_eligible=bool(cache['m1_eligible'][i]),M1_switched=bool(cache['m1_switched'][i]),
                 PCV_to_wet_guard=bool(guard[i]),wet_to_PCV_region_candidate=bool(flag[i]),
                 PED_candidate_available=bool(present[i]),region_veto=bool(veto[i]))
        for arm,z in commands.items():
            row[f'{arm}_predicted']=roles[z[i].argmax()]
            row.update({f'{arm}_{label}_score':float(z[i,j]) for j,label in enumerate(roles)})
        detail.append(row)
    write_csv('topcon_metrics.csv',table)
    write_csv('topcon_per_class.csv',classes)
    write_csv('topcon_confusion.csv',confusions)
    write_csv('topcon_paired_flips.csv',changes)
    write_csv('topcon_per_record.csv',detail)
    final.write_json(HERE/'completion.json',dict(exams=len(y),patients=len(set(patient)),classes_with_ground_truth=plan['metric_classes'],
        source_model_unchanged=True,target_fit=False,retfiner_proposals_changed=int((proposal.argmax(1)!=m12.argmax(1)).sum()),
        M1_eligible=int(cache['m1_eligible'].sum()),M1_switched=int(cache['m1_switched'].sum()),region_records=int(flag.sum()),
        region_boxes=region_meta,pcv_guard=int(guard.sum()),region_veto=int(veto.sum()),
        results={f.name:sha(f) for f in sorted(HERE.glob('topcon_*.csv'))}))
    print(totals,flush=True)


if __name__=='__main__':
    {'extract_retfiner':extract_retfiner,'score':score}[sys.argv[1]]()
