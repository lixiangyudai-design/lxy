"""Fixed CPU diagnostic of supplementary OCT section features."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
R = HERE.parent
RAW = R/'ei_raw_patch_region_probe_20261108/verified_download'
MATCHED = R/'msra_oct_pairwise_matched_20261128/verified_remote_bf16'
TRAIN = R/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
DEV = R/'ei_mmc_legacy_three_modules_pooled_audit_20261123'
SPLIT = R/'ei_patch_dual_stream_ablation_20261109/split_locked.json'
ARMS = ('scores', 'extra_global', 'anchor_local', 'extra_local')
N_COMPONENTS = 16
CLASSES = ('no_amd', 'dry_amd', 'PCV', 'wet_amd')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(name, rows):
    with (HERE/name).open('x', encoding='utf-8') as file:
        json.dump(rows, file, ensure_ascii=False, indent=2, allow_nan=False)


def source(path, manifest, pin=None):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if pin is not None:
        assert actual == pin, path
    manifest[path.relative_to(R).as_posix()] = actual
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def margin(values):
    return values[...,3]-values[...,2]


def load_pair(split, manifest):
    raw = source(RAW/f'{split}_raw_regions.npz', manifest,
                 read(RAW/'completed.json')['outputs'][split]['sha256'])
    if split=='train':
        old = source(TRAIN/'MSRA_ON_train610.npz', manifest,
                     read(TRAIN/'export_completed.json')['outputs']['MSRA_ON']['SHA256'])
    else:
        name = 'frozen_upstream/MSRA_ON.npz'
        old = source(DEV/name, manifest, read(DEV/'server_delivery.json')[name])
    assert len(raw['ids']) == len(set(raw['ids']))
    for key in ('ids','labels','counts','offsets','CFP_logits','native_per_view_OCT_logits'):
        assert np.array_equal(raw[key],old[key]), (split,key)
    assert len(raw['OCT_regions']) == raw['offsets'][-1] and np.array_equal(np.diff(raw['offsets']),raw['counts'])
    assert all(np.isfinite(raw[k]).all() for k in ('OCT_regions','native_per_view_OCT_logits'))
    return raw,old


def prepare(raw, old):
    selected = np.flatnonzero((raw['labels']>=2) & (raw['counts']>1))
    views = margin(raw['native_per_view_OCT_logits'].astype(float))
    anchors, extra_regions, score_values = [], [], []
    for i in selected:
        low, high = raw['offsets'][i:i+2]
        bag = raw['OCT_regions'][low:high].astype(np.float64)
        anchors.append(bag[0].reshape(-1))
        extra_regions.append(bag[1:].mean(0))
        score_values.append([margin(old['single_logits'][i].astype(float)),views[low],
                             views[low+1:high].mean(),high-low])
    extra_regions=np.asarray(extra_regions)
    return dict(idx=selected, scores=np.asarray(score_values),
                extra_global=extra_regions.mean(1),
                anchor_local=np.asarray(anchors),
                extra_local=extra_regions.reshape(len(extra_regions),-1))


def scores_for(fit, val, positions, which, truths):
    x,y=fit['scores'],val['scores']
    yfit=truths[fit['idx']][positions]==3
    if which!='scores':
        raw=fit[which][positions]
        pca=PCA(n_components=N_COMPONENTS, svd_solver='randomized', random_state=0)
        x_spatial=pca.fit_transform(raw)
        y_spatial=pca.transform(val[which])
        x=np.column_stack([x[positions],x_spatial])
        y=np.column_stack([y,y_spatial])
    else:
        x=x[positions]
    norm=StandardScaler().fit(x)
    model=LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, solver='lbfgs')
    model.fit(norm.transform(x),yfit)
    return model.decision_function(norm.transform(y))


def summarize(scores, target):
    correct=np.where(scores>0,3,2)
    return dict(n=len(target), PCV=int((target==2).sum()), wet=int((target==3).sum()),
                AUC=float(roc_auc_score(target==3,scores)), right=int((correct==target).sum()),
                PCV_to_wet=int(((target==2)&(correct==3)).sum()),
                wet_to_PCV=int(((target==3)&(correct==2)).sum()))


def evaluate_selector(base, rank, labels, indexes, signed):
    revised=base.copy()
    # The diagnostic selector arbitrates only previously identified PCV/wet agreement conflicts.
    applicable=(base[indexes]==2)&(rank[indexes]==3)
    taken=applicable&(signed>0)
    revised[indexes[taken]]=rank[indexes[taken]]
    return dict(eligible=int(applicable.sum()), switched=int(taken.sum()),
                corrected=int(((base!=labels)&(revised==labels)).sum()),
                harmed=int(((base==labels)&(revised!=labels)).sum()),
                correct=int((revised==labels).sum()),
                PCV_to_wet=int(((labels==2)&(revised==3)).sum()),
                wet_to_PCV=int(((labels==3)&(revised==2)).sum()))


def main():
    manifest={}
    raw_t, old_t=load_pair('train',manifest)
    raw_v, old_v=load_pair('val',manifest)
    ce_rank='CE_SUPCON/validation_step0147.npz'
    final=source(MATCHED/'validation_step0147.npz',manifest,
                 read(MATCHED/'download_SHA256.json')[ce_rank])
    assert all(np.array_equal(final[k],old_v[k]) for k in ('ids','labels','counts'))
    assert not set(raw_t['ids']) & set(raw_v['ids'])
    fit, val=prepare(raw_t,old_t),prepare(raw_v,old_v)
    tf, vf=fit['idx'],val['idx']
    split=read(SPLIT)
    assert set(split['fit_ids']).isdisjoint(split['holdout_ids'])
    assert set(split['fit_ids'])|set(split['holdout_ids'])==set(raw_t['ids'])
    manifest[SPLIT.relative_to(R).as_posix()]=hashlib.sha256(SPLIT.read_bytes()).hexdigest()
    ix_a=np.flatnonzero(np.isin(raw_t['ids'][tf],split['fit_ids']))
    ix_b=np.flatnonzero(np.isin(raw_t['ids'][tf],split['holdout_ids']))
    assert len(ix_a)+len(ix_b)==len(tf)
    tv,y=raw_t['labels'],raw_v['labels']
    b=old_v['single_logits'].argmax(1);r=final['single'].argmax(1)
    focus=(y>=2)&(b==2)&(r==3)
    print('focus', Counter((int(c),int(n>1)) for c,n in zip(y[focus],raw_v['counts'][focus])))
    report=dict(index_counts=dict(fit=len(ix_a), internal=len(ix_b),dev=len(vf)),
                support={
                    'fit': dict(Counter(CLASSES[c] for c in tv[tf][ix_a])),
                    'internal': dict(Counter(CLASSES[c] for c in tv[tf][ix_b])),
                    'dev': dict(Counter(CLASSES[c] for c in y[vf]))},
                development_scope='Repeated development set; original backbone saw the training pool',
                sources=manifest, baseline_selector=evaluate_selector(b,r,y,vf,-np.ones(len(vf))),
                focus=dict(PCV=int((focus&(y==2)).sum()),wet=int((focus&(y==3)).sum()),
                           multiPCV=int((focus&(y==2)&(raw_v['counts']>1)).sum()),
                           multiwet=int((focus&(y==3)&(raw_v['counts']>1)).sum())),
                baseline_single=dict(internal=summarize(fit['scores'][ix_b,0],tv[tf][ix_b]),
                                     dev=summarize(val['scores'][:,0],y[vf])),
                probes={})
    sample_records={}
    for index in np.flatnonzero(focus):
        sample_records[index]=dict(record=raw_v['ids'][index],truth=CLASSES[y[index]],
                                   oct_views=int(raw_v['counts'][index]),
                                   original=CLASSES[b[index]], alternative=CLASSES[r[index]])
    val_by_index={i:j for j,i in enumerate(vf)}
    for which in ARMS:
        internal=scores_for(fit,fit,ix_a,which,tv)[ix_b]
        dev=scores_for(fit,val,ix_a,which,tv)
        relevant=focus[vf]
        report['probes'][which]=dict(internal=summarize(internal,tv[tf][ix_b]),
                                    dev=summarize(dev,y[vf]),
                                    selector=evaluate_selector(b,r,y,vf,dev),
                                    focus_with_extra=summarize(dev[relevant],y[vf][relevant]))
        for i,row in sample_records.items():
            j=val_by_index.get(i)
            row[which]=float(dev[j]) if j is not None else 'NO_EXTRA_OCT'
    local=report['probes']['extra_local']
    report['decision_checks']={
        'local_above_both_score_and_global_internal_AUC':all(
           local['internal']['AUC']>report['probes'][a]['internal']['AUC'] for a in ('scores','extra_global')),
        'local_above_both_score_and_global_dev_AUC':all(
           local['dev']['AUC']>report['probes'][a]['dev']['AUC'] for a in ('scores','extra_global')),
        'local_corrects_with_zero_added_errors':local['selector']['corrected']>0 and local['selector']['harmed']==0,
    }
    dump('results.json',report)
    with (HERE/'9例分歧证据.csv').open('x',encoding='utf-8-sig',newline='') as file:
        rows=list(sample_records.values())
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k!='sources'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        main()
