"""Independently compare the three existing OCT readouts without inference."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R.parent))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate

CHAIN = R/'ei_upstream_excluded_single_chain_20261116_posix_verified'
OLD = R/'ei_mmc_legacy_three_modules_pooled_audit_20261123'
TAGS = ('single', 'mean', 'mean_median')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotation(path):
    return [line.rsplit('\t',1) for line in path.read_text(encoding='utf-8-sig').splitlines() if line]


def paths(ids, modality):
    return {s for rec in ids for s in rec.split(',')[modality].split()}


def summarize(y, counts, values, cohort):
    base = values[0].argmax(1)
    rows=[]
    groups = {'all':counts>=1,'K1':counts==1,'K2':counts==2,
              'K3_plus':counts>=3,'K2_plus':counts>=2}
    for group, use in groups.items():
        if not use.any():
            continue
        ids=np.flatnonzero(use)
        q=y[ids]
        t=(q==2)|(q==3)
        for tag, score in zip(TAGS, values):
            z=score[ids].astype(float)
            now=z.argmax(1)
            prev=base[ids]
            pure=t.any() and len(set(q[t]))==2
            row=dict(cohort=cohort,subset=group,method=tag,n=len(q),PCV=int((q==2).sum()),
                     wet=int((q==3).sum()),n_correct=int((now==q).sum()),
                     pcv_to_wet=int(((q==2)&(now==3)).sum()),
                     wet_to_pcv=int(((q==3)&(now==2)).sum()),
                     corrected_vs_single=int(((prev!=q)&(now==q)).sum()),
                     harmed_vs_single=int(((prev==q)&(now!=q)).sum()),
                     changes_vs_single=int((prev!=now).sum()),
                     pair_auc=float(roc_auc_score(q[t]==3,(z[t,3]-z[t,2]))) if pure else None,
                     mAP=None, mAUC=None,MacroF1=None)
            if set(q)=={0,1,2,3}:
                metrics=evaluate(z,q)['metrics']['softmax']
                row.update(mAP=metrics['mAP'],mAUC=metrics['mAUC'],MacroF1=metrics['F1'])
            rows.append(row)
    return rows


def main():
    sources={}
    def pinned(path, authority):
        actual=sha(path)
        assert actual==authority,path
        sources[path.relative_to(R).as_posix()]=actual
        return path
    arc=CHAIN/'verified_download'
    new=pinned(arc/'heldout122_outputs.npz',read(arc/'export_completed.json')['output_SHA256'])
    old_rel='frozen_upstream/MSRA_ON.npz'
    old=pinned(OLD/old_rel,read(OLD/'server_delivery.json')[old_rel])
    protocol=read(CHAIN/'protocol_locked.json')
    complete=read(CHAIN/'completion_verified.json')
    assert protocol['upstream_excluded']==complete['upstream_excluded_records']==122
    assert protocol['unique_fit']==complete['model_training_records']==488
    assert complete['four_condition_metrics_independent_recompute']=='PASS_EXACT'
    split=read(pinned(CHAIN/'split_locked.json',protocol['split_SHA256']))
    loc=arc/'collections'
    file1='collections/fit_balance/anno.txt'
    file2='collections/heldout122/anno.txt'
    fit=annotation(pinned(arc/file1,protocol['payload_SHA256'][file1]))
    out=annotation(pinned(arc/file2,protocol['payload_SHA256'][file2]))
    a={x[0] for x in fit};b={x[0] for x in out}
    assert len(a)==488 and len(b)==122
    assert a==set(split['fit_ids']) and b==set(split['holdout_ids'])
    assert not a&b
    label={'no_amd':0,'dry_amd':1,'pcv':2,'wet_amd':3}
    checks=dict(train_unique=len(a),holdout_unique=len(b),shared_record_ids=len(a&b),
                shared_CFP_file_paths=len(paths(a,0)&paths(b,0)),
                shared_OCT_file_paths=len(paths(a,1)&paths(b,1)),
                patient_identity='UNKNOWN',
                fresh_confirmatory_set='NOT_IDENTIFIED_IN_AUDITED_LOCAL_RESOURCES')
    with np.load(new,allow_pickle=False) as q:
        assert q['ids'].tolist()==split['holdout_ids']==[row[0] for row in out]
        assert q['labels'].tolist()==[label[row[1]] for row in out]
        z=[q['new_EI_MSRA_'+k] for k in ('single','mean','median')]
        y,n=q['labels'],q['counts']
        pred=[s.argmax(1) for s in z]
        checks['mean_to_median_any_pred_change']=int((pred[1]!=pred[2]).sum())
        result=summarize(y,n,z,'upstream_excluded122')
    with np.load(old,allow_pickle=False) as q:
        assert len(q['ids'])==79
        result+=summarize(q['labels'],q['counts'],
            [q[k] for k in ('single_logits','native_mean_logits','baseline_logits')],'historical_dev79')
    for source in (CHAIN/'completion_verified.json', CHAIN/'protocol_locked.json',
                   R/'ei_m3_confirmed_flip_independent_readiness_20261123/逐图确认版与新评价数据核查.md'):
        sources[source.relative_to(R).as_posix()]=sha(source)
    with (HERE/'三种OCT读出对照.csv').open('x',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    with (HERE/'来源与资格.json').open('x',encoding='utf-8') as file:
        json.dump(dict(sources=sources,eligibility=checks,training=0,inference=0,Test_read=False),
                  file,ensure_ascii=False,indent=2)
    print(checks)
    for row in result:
        if row['subset'] in ('all','K2_plus','K3_plus'):
            print(row)


if __name__=='__main__':
    main()
