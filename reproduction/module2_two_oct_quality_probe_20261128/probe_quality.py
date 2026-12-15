"""Zero-training quality-gate diagnostic on exactly-two-OCT records."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
R = HERE.parent
IMAGES = Path('D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData').resolve()
INTERNAL = R/'ei_upstream_excluded_single_chain_20261116_posix_verified'
DEV = R/'ei_mmc_legacy_three_modules_pooled_audit_20261123'
CLASSES = ('no_amd', 'dry_amd', 'PCV', 'wet_amd')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached(path, expected, sources):
    actual=sha(path)
    assert actual==expected,path
    sources[path.relative_to(R).as_posix()]=actual
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def image_proxies(relative):
    path=(IMAGES/relative).resolve()
    assert path.is_relative_to(IMAGES/'oct') and path.is_file(),path
    with Image.open(path) as im:
        im.load()
        x=np.asarray(im.convert('L'),dtype=np.float64)/255
    # ROQUS describes these classical metrics as alternatives to its trained model.
    # Remove identically black columns, where peak/mean would be undefined.
    x=x[:,x.mean(0)>0]
    assert x.size>0 and x.shape[0]>=16 and x.shape[1]>=16
    snr=float(np.percentile(x.max(0)/x.mean(0),25))
    upper=x.shape[0]//4
    strength=float(np.percentile(np.partition(x,-upper,axis=0)[-upper:].mean(0),25))
    return snr,strength,sha(path)


def indicators(z,y,base):
    a=z.argmax(1)
    b=base.argmax(1)
    return dict(n=len(y),right=int((a==y).sum()),
                corrected=int(((b!=y)&(a==y)).sum()),
                harmed=int(((b==y)&(a!=y)).sum()),
                pcv_to_wet=int(((y==2)&(a==3)).sum()),
                wet_to_pcv=int(((y==3)&(a==2)).sum()))


def collect(cohort, raw, keys):
    ids,y,n,paths,off=(raw[k] for k in ('ids','labels','counts','OCT_paths','offsets'))
    assert len(ids)==len(set(ids)) and np.array_equal(np.diff(off),n)
    assert off[-1]==len(paths)
    single,mean,median=(raw[k].astype(float) for k in keys[:3])
    views=raw[keys[3]].astype(float)
    dual=n==2
    assert np.array_equal(mean[dual],median[dual])
    selected={
        'single':single.copy(),
        'mean_on_K2':median.copy(),
        'fallback_on_conflict':median.copy(),
        'confidence_guard':median.copy(),
        'snr_quality_guard':median.copy(),
        'signal_strength_guard':median.copy(),
    }
    records=[]
    for i in np.flatnonzero(dual):
        a,b=off[i:i+2]
        candidate=paths[a:b].tolist()
        assert candidate==sorted(ids[i].split(',')[1].split())
        assert len(set(candidate))==2
        q1,s1,h1=image_proxies(candidate[0])
        q2,s2,h2=image_proxies(candidate[1])
        log=views[a:b]
        votes=log.argmax(1)
        neg=log-log.max(1,keepdims=True)
        max_prob=(1/np.exp(neg).sum(1)).tolist()
        old=single[i].argmax(); avg=mean[i].argmax()
        opposing=votes[0]!=votes[1]
        action=opposing and old!=avg
        guards=dict(fallback_on_conflict=False,confidence_guard=max_prob[1]>max_prob[0],
                    snr_quality_guard=q2>q1,signal_strength_guard=s2>s1)
        for method, accept in guards.items():
            if action and not accept:
                selected[method][i]=single[i]
        row=dict(cohort=cohort,record_id=ids[i],true_class=CLASSES[y[i]],
                 first_OCT=candidate[0],second_OCT=candidate[1],first_SHA256=h1,second_SHA256=h2,
                 same_image_bytes=h1==h2,
                 snr_first=q1,snr_second=q2,strength_first=s1,strength_second=s2,
                 confidence_first=max_prob[0],confidence_second=max_prob[1],
                 vote_first=CLASSES[votes[0]],vote_second=CLASSES[votes[1]],
                 single=CLASSES[old],equal_weight=CLASSES[avg],
                 conflict=bool(opposing),flip_on_aggregation=bool(old!=avg),
                 eligible=bool(action),
                 aggregation_corrected=bool(old!=y[i] and avg==y[i]),
                 aggregation_harmed=bool(old==y[i] and avg!=y[i]))
        for method,z in selected.items():
            row[method+'_prediction']=CLASSES[z[i].argmax()]
        records.append(row)
    result=[]
    vulnerable=np.array([r['eligible'] for r in records],dtype=bool)
    conflict=np.array([r['conflict'] for r in records],dtype=bool)
    k2=np.flatnonzero(dual)
    cohorts={'all':np.arange(len(y)),'two_OCT':k2,'two_OCT_disagree':k2[conflict],
             'two_OCT_disagree_and_flip':k2[vulnerable]}
    for group,ix in cohorts.items():
        for method,z in selected.items():
            result.append(dict(cohort=cohort,subset=group,method=method,
                               **indicators(z[ix],y[ix],single[ix])))
    return records,result


def table(name, rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    src={}
    old=INTERNAL/'verified_download'
    split=read(INTERNAL/'split_locked.json')
    complete=read(INTERNAL/'completion_verified.json')
    assert complete['upstream_excluded_records']==122 and complete['model_training_records']==488
    assert not (set(split['fit_ids'])&set(split['holdout_ids']))
    a=cached(old/'heldout122_outputs.npz',read(old/'export_completed.json')['output_SHA256'],src)
    assert a['ids'].tolist()==split['holdout_ids']
    p='frozen_upstream/MSRA_ON.npz'
    b=cached(DEV/p,read(DEV/'server_delivery.json')[p],src)
    all_cases=[];metrics=[]
    for name,raw,k in (
        ('upstream_excluded122',a,('new_EI_MSRA_single','new_EI_MSRA_mean','new_EI_MSRA_median','OCT_per_view_logits')),
        ('historical_dev79',b,('single_logits','native_mean_logits','baseline_logits','native_per_view_OCT_logits'))):
        c,m=collect(name,raw,k)
        all_cases+=c; metrics+=m
    table('双切片质量及分类明细.csv',all_cases)
    table('质量保护对照.csv',metrics)
    with (HERE/'execution.json').open('x',encoding='utf-8') as f:
        json.dump(dict(sources=src,train_calls=0,EI_forward_calls=0,formal_Test_read=False,
          primary_signal='P25 of the peak-to-mean column ratio, exclude identically black columns',
          secondary_signal='P25 of mean top quarter intensities across columns',
          rule='With K=2 conflicting slice argmax and meaningful aggregated class change, accept mean only when second score exceeds first; otherwise use unchanged single. K!=2 retains existing corrected output.',
          all_thresholds_fixed=True,patient_independence='UNKNOWN'),f,ensure_ascii=False,indent=2)
    for r in metrics:
        if r['subset'] in ('two_OCT','two_OCT_disagree_and_flip'):
            print(r)
    for x in all_cases:
        if x['eligible']:
            print(x['cohort'],x['true_class'],x['single'],x['equal_weight'],
                  'second-first=',round(x['snr_second']-x['snr_first'],4),
                  round(x['strength_second']-x['strength_first'],4),
                  'quality accepted:',x['snr_quality_guard_prediction']==x['equal_weight'])


if __name__=='__main__':
    main()
