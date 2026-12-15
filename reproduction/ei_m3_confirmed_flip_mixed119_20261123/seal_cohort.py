"""Seal the exact historical 40+79 evaluation roster and upstream assets."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
ROOT=REPRO.parent
OLD=REPRO/'ei_mmc_legacy_three_modules_pooled_audit_20261123'
FORMAL=REPRO/'ei_formal_Test_fixed8_20261116'
HOLD=REPRO/'ei_m3_flip_only_holdout122_20261123'
PATCH=REPRO/'ei_m3_spatial_evidence_matched_20261123'
LOCK=REPRO/'ei_m3_confirmed_flip_independent_readiness_20261123'
CHAIN=REPRO/'ei_correction_calibration_protocol_20261118'
CLASSES=('no_amd','dry_amd','pcv','wet_amd')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def rows(p):
    return [q.rsplit('\t',1) for q in p.read_text(encoding='utf-8-sig').splitlines() if q.strip()]


def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def images(rs):
    return {img for record,_ in rs for group in record.split(',') for img in group.split()}


def main():
    prior=read(OLD/'protocol.json')
    ancestry=read(HOLD/'protocol.json')['frozen_ancestors']
    assert tuple(prior['class_order'])==CLASSES
    assert sha(CHAIN/'split_execution.json')==ancestry['split_sha256']
    assert sha(PATCH/'fit_sealed.json')==ancestry['fit_sealed_sha256']
    sources={str(x.relative_to(ROOT)).replace(chr(92),'/'):sha(x) for x in (
        OLD/'protocol.json',OLD/'dev40_selected.csv',HOLD/'extract.py',HOLD/'evaluate.py',LOCK/'frozen_writeback.py',LOCK/'protocol.json',
        PATCH/'fit_sealed.json',PATCH/'fit.py',CHAIN/'split_execution.json',ROOT/'datasplit/mmc-amd_test/anno.txt',
        ROOT/'datasplit/mmc-amd_val/anno.txt')}
    old_sums={name:h for h,name in (line.split('  ',1) for line in (OLD/'results_SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines())}
    for name in ('protocol.json','dev40_selected.csv','all_metrics.csv'):
        assert sha(OLD/name)==old_sums[name]
    val_path=ROOT/'datasplit/mmc-amd_val/anno.txt'
    assert sha(val_path)==prior['dev79_SHA256']
    dev_all=rows(val_path)
    selected=csvrows(OLD/'dev40_selected.csv')
    indices=[int(r['original_index']) for r in selected]
    assert indices==prior['selected_indices']
    dev=[dev_all[i] for i in indices]
    assert dev==[[r['record_id'],r['truth']] for r in selected]
    assert len(dev)==40 and all(sum(y==k for _,y in dev)==10 for k in CLASSES)
    archive=FORMAL/'results/all8_predictions_with_labels.npz'
    assert sha(archive)==prior['original_test_archive_SHA256']
    formal=rows(ROOT/'datasplit/mmc-amd_test/anno.txt')
    assert len(formal)==79
    with np.load(archive,allow_pickle=False) as saved:
        identities=dict(zip(saved['record_ids'].tolist(),saved['labels'].tolist()))
    # Keep the exact archived Test order used in the historical mixed evaluation.
    assert {r:CLASSES.index(y) for r,y in formal}==identities and len(identities)==79
    test=[[r,CLASSES[c]] for r,c in identities.items()]
    train=rows(CHAIN/'collections/upstream_unique/anno.txt')
    cal=rows(CHAIN/'collections/calibration97/anno.txt')
    reserved=rows(CHAIN/'collections/development122/anno.txt')
    s1,s2=(set(r for r,_ in part) for part in (test,dev))
    assert len(s1)==79 and len(s2)==40 and not s1&s2
    assert not images(test)&images(dev)
    evaluated=test+dev
    for subset in (train,cal,reserved):
        assert not (s1|s2)&{r for r,_ in subset}
        assert not images(evaluated)&images(subset)
    assert len(train)==390 and len(cal)==97 and len(reserved)==122
    ann={}
    for name,part in [('test79',test),('dev40',dev)]:
        dest=HERE/'collections'/name/'anno.txt'
        dest.parent.mkdir(parents=True)
        with dest.open('x',encoding='utf8',newline='\n') as f:
            f.write(''.join(r+'\t'+y+'\n' for r,y in part))
        ann[name]={'path':f'collections/{name}/anno.txt','sha256':sha(dest),'N':len(part)}
    obj=dict(status='SEALED_BEFORE_FORWARDS',role='119 historical mixed exact roster',
           original_formal_test_in_scope=True, patient_independence='UNKNOWN',
           cohort_order=['test79','dev40'],roles=ann,
           variants=['EI','EI_MSRA','EI_MSRA_M2','flip_only','confirmed_flip'],
           pretrained_chain='390-only; identical checkpoints and adapter to the 97/122 work',
           correction='locked permuted-layout Patch readout and frozen slice confirmation at strict positive margin',
           no_fit=True,gpu_forward_only=True,source_image_overlap_with_existing_fits_and_development_roles=False,
           previous_test_roster_archive_SHA256=prior['original_test_archive_SHA256'],
           frozen_ancestors=ancestry,source_SHA256= sources)
    with (HERE/'protocol.json').open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
    print({k:v['N'] for k,v in ann.items()})

if __name__=='__main__':
    main()

