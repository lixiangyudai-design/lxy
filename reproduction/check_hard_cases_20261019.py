"""Serial, read-only case audit; existing predictions only, never trains a model."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData')
OUT = ROOT/'reproduction/mS2_audit_20261019/case_audit'
CLASSES = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(name, obj):
    p = OUT/name
    if p.exists():
        raise RuntimeError('Refuse overwrite: '+str(p))
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def parse_manifest(split):
    path = ROOT/f'datasplit/mmc-amd_{split}/anno.txt'
    rows = []
    for n, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        key, label = line.split('\t')
        groups = key.split(',')
        assert len(groups) == 2 and label in CLASSES
        rows.append(dict(id=key, label=label, y=CLASSES.index(label), line=n,
                         paths=[g.split() for g in groups], selected=[sorted(g.split())[0] for g in groups]))
    assert len(rows) == len({r['id'] for r in rows})
    return rows

def prediction_rows(split):
    suffix = 'val' if split == 'val' else 'test_replay'
    rows = parse_manifest(split)
    arrays = [np.load(ROOT/f'reproduction/mS2_audit_20261019/baseline_cosine_nll_seed{s}_{suffix}_raw.npz') for s in range(3)]
    for row in rows:
        preds=[]
        for a in arrays:
            indices=np.flatnonzero(a['ids']==row['id'])
            assert len(indices)==1
            i=int(indices[0]); assert int(a['labels'][i])==row['y']
            preds.append(int(a['fused_logits'][i].argmax()))
        row['baseline_predictions']=preds
        row['wrong_seed_count']=sum(v!=row['y'] for v in preds)
        row['prediction_names']=[CLASSES[v] for v in preds]
    for a in arrays:a.close()
    return rows

def filename_identity(p):
    stem=Path(p).stem
    match=re.fullmatch(r'[fo]-([hdpw])-(.+?)(?:_(\d+))?',stem,re.I)
    assert match, stem
    return {'prefix':match.group(1).lower(), 'source_eye_token':match.group(2).lower()}

def main():
    if OUT.exists():raise RuntimeError('Refuse existing audit directory')
    OUT.mkdir(parents=True)
    old=read(ROOT/'reproduction/data_integrity.json')
    remote=read(ROOT/'reproduction/remote_logs/data_integrity_remote.json')
    old_files={x['relative_path']:x for x in old['files']}
    remote_files={x['relative_path']:x for x in remote['files']}
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json')
    assert mapping==dict(zip(CLASSES,range(4)))==old['mapping']==remote['mapping']
    manifest_checks={}
    for split in ['train','val','test']:
        actual=digest(ROOT/f'datasplit/mmc-amd_{split}/anno.txt')
        assert actual==old['manifests'][split]['sha256']==remote['manifests'][split]['sha256']
        manifest_checks[split]=actual
    val=prediction_rows('val'); test=prediction_rows('test')
    # All validation cases, only already-observed persistent baseline test errors,
    # and all dry-AMD training cases for structural/quality context.
    train_dry=[r for r in parse_manifest('train') if r['label']=='dry_amd']
    selected={'val':val,'test_persistent_errors':[r for r in test if r['wrong_seed_count']==3], 'train_dry':train_dry}
    paths=sorted({p for rows in selected.values() for r in rows for group in r['paths'] for p in group})
    file_metrics=[]
    for relative in paths:
        path=DATA/relative
        assert path.resolve().is_relative_to(DATA.resolve())
        data=path.read_bytes(); h=hashlib.sha256(data).hexdigest()
        assert h==old_files[relative]['encoded_sha256']==remote_files[relative]['encoded_sha256']
        bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.ndim==3 and bgr.shape[2]==3
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        file_metrics.append(dict(path=relative,sha256=h,shape=list(bgr.shape),
            gray_mean=float(gray.mean()),gray_std=float(gray.std()),
            dark_pixel_fraction=float((gray<=5).mean()),bright_pixel_fraction=float((gray>=250).mean()),
            laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var())))
    pairing_issues=[]
    for group, rows in selected.items():
        for row in rows:
            identities=[[filename_identity(p) for p in ps] for ps in row['paths']]
            prefixes={x['prefix'] for xs in identities for x in xs}
            expected={'no_amd':'h','dry_amd':'d','pcv':'p','wet_amd':'w'}[row['label']]
            tokens=[{x['source_eye_token'] for x in xs} for xs in identities]
            if prefixes!={expected} or tokens[0]!=tokens[1]:
                pairing_issues.append(dict(group=group,id=row['id'],expected_prefix=expected,identities=identities))
    # Metadata references can confirm filename membership, not clinical identity.
    indices=DATA.parent/'ImageSets'
    index_membership=[]
    for modality,index_name in enumerate(['cfp','oct']):
        known=set((indices/f'{index_name}.txt').read_text(encoding='utf-8-sig').splitlines())
        selected_paths={p for rows in selected.values() for r in rows for p in r['paths'][modality]}
        missing=[p for p in sorted(selected_paths) if Path(p).stem not in known]
        index_membership.append(dict(modality=index_name,checked=len(selected_paths),not_in_image_index=missing))
    val_persistent=[r for r in val if r['wrong_seed_count']==3]
    report=dict(created_at=datetime.now().astimezone().isoformat(),mode='serial single-agent validate',
        no_training=True,no_new_inference=True,no_labels_or_splits_changed=True,
        reused_full_integrity_totals=old['totals'],manifest_hashes_match_local_and_archived_server=manifest_checks,
        mapping=mapping,checked_files=len(paths),file_hashes_match_local_and_archived_server=True,
        case_counts={k:len(v) for k,v in selected.items()},
        validation_error_seed_count_distribution=dict(Counter(r['wrong_seed_count'] for r in val)),
        validation_persistent_errors=val_persistent,already_observed_test_persistent_errors=selected['test_persistent_errors'],
        filename_pair_label_issues=pairing_issues,image_index_membership=index_membership,
        technical_image_metrics_note='Descriptive native-image metrics only; OCT/CFP and different acquisition sizes are not comparable quality scales. No validated exclusion or diagnosis thresholds.',
        limitations=['Filename and image-index consistency do not independently validate clinical pairing or disease labels.',
                      'Test cases are descriptive error review only, never used for threshold fitting, checkpoint or training protocol selection.',
                      'Pixel checks cannot verify patient-level split independence or specialist clinical grading.',
                      'Server file comparison uses the archived 2026-10-17 audit, not a new live server filesystem hash.'],
        files=file_metrics,all_validation_cases=val)
    save('case_audit.json',report)
    with (OUT/'validation_cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['line','label','wrong_seeds','seed0','seed1','seed2','CFP_selected','OCT_selected','OCT_alternatives'])
        for r in val:w.writerow([r['line'],r['label'],r['wrong_seed_count'],*r['prediction_names'],*r['selected'],len(r['paths'][1])])
    # Scientific contact sheets use the original decoded images and preserve aspect ratio.
    for name,rows in [('validation_persistent',val_persistent),('test_persistent_descriptive',selected['test_persistent_errors'])]:
        for start in range(0,len(rows),6):
            subset=rows[start:start+6]
            fig,axes=plt.subplots(len(subset),2,figsize=(11,3*len(subset)),squeeze=False)
            for i,r in enumerate(subset):
                for m,relative in enumerate(r['selected']):
                    im=cv2.imdecode(np.frombuffer((DATA/relative).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                    axes[i,m].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));axes[i,m].axis('off')
                    axes[i,m].set_title(f"line {r['line']} | {r['label']} | {'CFP' if m==0 else 'OCT'}\n{Path(relative).name}",fontsize=9)
                axes[i,0].text(0,-.04,'preds: '+','.join(r['prediction_names']),transform=axes[i,0].transAxes,fontsize=8)
            fig.suptitle(name+' | source labels; no clinical re-grading',fontsize=11)
            fig.tight_layout();fig.savefig(OUT/f'{name}_{start//6+1}.png',dpi=130);plt.close(fig)
    print(json.dumps({k:report[k] for k in ['checked_files','case_counts','validation_error_seed_count_distribution','filename_pair_label_issues','image_index_membership']},ensure_ascii=True))

if __name__=='__main__':main()
