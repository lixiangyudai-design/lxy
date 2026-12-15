"""Seal the replay equivalence and audit only already-approved non-Test manifests."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
ROOT=REPRO.parent
CHAIN=REPRO/'ei_correction_calibration_protocol_20261118'
PATCH=REPRO/'ei_m3_spatial_evidence_matched_20261123'
HOLD=REPRO/'ei_m3_flip_only_holdout122_20261123'
PREV=REPRO/'ei_m3_slice_supported_flip_audit_20261123'
sys.path.insert(0,str(PATCH))
import fit as reference
from frozen_writeback import confirm_oct_flip


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotation(path):
    lines=[q.rsplit('\t',1) for q in path.read_text(encoding='utf-8-sig').splitlines() if q.strip()]
    assert len({r for r,y in lines})==len(lines)
    return dict(lines)


def old_inputs():
    old=reference.read(PREV/'audit.json')
    files=old['inputs_SHA256']
    payload={}
    for p,h in files.items():
        path=Path(p)
        payload[path.name]=reference.arrays(path,h)
    return payload


def main():
    locked=reference.read(HERE/'protocol.json')
    for rel,wanted in locked['pinned_parent_assets'].items():
        assert digest(REPRO/rel)==wanted
    doc=reference.read(CHAIN/'split_execution.json')
    train=annotation(ROOT/'datasplit/mmc-amd_train/anno.txt')
    val=annotation(ROOT/'datasplit/mmc-amd_val/anno.txt')
    roles={}
    for role,key in [('upstream_unique','upstream_ids'),('calibration97','calibration_ids'),
                     ('development122','development_ids'),('quarantine1','quarantine_ids')]:
        path=CHAIN/'collections'/role/'anno.txt'
        rows=annotation(path)
        assert list(rows)==doc[key] and all(train[k]==v for k,v in rows.items())
        roles[role]=set(rows)
    role_sets=list(roles.values())
    assert all(not x&y for i,x in enumerate(role_sets) for y in role_sets[i+1:])
    assert len(train)==610 and set(train)==set().union(*role_sets)
    assert len(val)==79 and not set(train)&set(val)
    quarantine=annotation(CHAIN/'collections/quarantine1/anno.txt')
    with (PREV/'flip_cases.csv').open(encoding='utf-8-sig',newline='') as h:
        expected={s:{row['record_id'] for row in csv.DictReader(h) if row['split']==s and row['confirmed']=='True'} for s in ['122']}
    with (PREV/'flip_cases.csv').open(encoding='utf-8-sig',newline='') as h:
        expected['97']={row['record_id'] for row in csv.DictReader(h) if row['split']=='97' and row['confirmed']=='True'}
    data=old_inputs()
    report={}
    for k,pred,bag,variant in [('97','calibration_outputs.npz','calibration97_responses.npz','permuted_layout'),
                                ('122','holdout_outputs.npz','development122_responses.npz','flip_only')]:
        z,d=data[pred],data[bag]
        assert np.array_equal(z['ids'],d['ids'])
        assert np.array_equal(z['labels'],d['labels'])
        out,accepted=confirm_oct_flip(z['baseline'],z[variant],d['slice_scores'],d['offsets'])
        assert set(z['ids'][accepted])==expected[k]
        assert np.array_equal(out[~accepted],z['baseline'][~accepted])
        count=int((out.argmax(1)==z['labels']).sum())
        assert count=={'97':79,'122':102}[k]
        report[k]=dict(accepted=int(accepted.sum()),correct=count,exact_fallback=True)
    # Tie on a single slice provides no confirmation. A later slice can confirm.
    a=np.array([[0.,0.,2.,1.],[0.,0.,2.,1.]])
    b=np.array([[0.,0.,1.,2.],[0.,0.,1.,2.]])
    h=np.array([[0.,0.,2.,2.],[0.,0.,2.,2.],[0.,0.,1.,2.]])
    out,accept=confirm_oct_flip(a,b,h,np.array([0,1,3]))
    assert accept.tolist()==[False,True] and np.array_equal(out[0],a[0]) and np.array_equal(out[1],b[1])
    topcon=reference.read(REPRO/'ei_legacy_three_module_topcon_multilabel_20261123/experiment_protocol.json')
    assert 'PCV' not in topcon['label_order'] and 'wAMD' in topcon['label_order']
    result=dict(
        status='FROZEN_AND_REPLAY_VERIFIED; NEW_ELIGIBLE_COHORT_NOT_AVAILABLE',
        models_or_weights_updated=False,formal_Test_opened=False,
        development_replays_only=report,
        MMC_source_train_unique=len(train),MMC_source_val_unique=len(val),
        MMC_train_role_counts={k:len(v) for k,v in roles.items()},
        MMC_train_records_unassigned=0,quarantine_class_counts=dict(Counter(quarantine.values())),
        patient_independence='UNKNOWN',
        TOPCON_label_order=topcon['label_order'],
        APTOS2021='lead only: verify true CFP vs scan localizer, paired baseline images, distinct PCV/wet labels, stable patient IDs and data use authorisation before scoring',
        PCO_nAMD='public schema with MNV Type1/2/3/Mix; PCV-ready label distinction unverified')
    reference.write(HERE/'readiness.json',result)
    print(result)


if __name__=='__main__':
    main()

