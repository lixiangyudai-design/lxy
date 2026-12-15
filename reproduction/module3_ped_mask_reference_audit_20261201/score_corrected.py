"""Score saved predictions using the author's color reference to decode masks."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

HERE = Path(__file__).resolve().parent
COLORS = dict(background=(0,0,0), SRF=(255,0,0), PED=(0,0,255), IRF=(0,255,0), SHRM=(255,255,0),
              IS_OS=(255,0,255))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mapping():
    with Image.open(HERE/'author_50_6.jpg') as image:
        rgb=np.array(image.convert('RGB'),dtype=np.int32)
    with Image.open(HERE/'author_50_6_mask.png') as image:
        idx=np.array(image)
    assert idx.shape==rgb.shape[:2]==(380,570)
    color_dist=((rgb[:,:,None,:]-np.array(list(COLORS.values()))[None,None,:,:])**2).sum(-1)
    closest=color_dist.argmin(-1)
    stable=color_dist.min(-1)<=35**2
    match=np.bincount(6*idx[stable]+closest[stable],minlength=36).reshape(6,6)
    assert (match.sum(axis=1)>0).all()
    assert np.array_equal(match.sum(1),match.max(1)), match
    names=list(COLORS)
    mapped={i:names[match[i].argmax()] for i in range(6)}
    assert len(set(mapped.values()))==6
    return mapped,match


def score(gt,out):
    a,b,n=map(int,(gt.sum(),out.sum(),(gt&out).sum()))
    hd95=None
    if a and b:
        u,v=gt^binary_erosion(gt),out^binary_erosion(out)
        uv,vu=distance_transform_edt(~v)[u],distance_transform_edt(~u)[v]
        hd95=float(max(np.quantile(uv,0.95),np.quantile(vu,0.95)))
    return dict(reference_pixels=a,predicted_pixels=b,overlap_pixels=n,
                dice=2*n/(a+b) if a+b else None,
                iou=n/(a+b-n) if a+b else None,
                hd95_px=hd95)


def main():
    proved,match=mapping()
    label_id=next(i for i,label in proved.items() if label=='PED')
    assert label_id==3 and proved[2]=='IRF'
    pairs=json.loads((HERE/'reference_manifest.json').read_text())['records']
    provenance=json.loads((HERE/'publication_comparison.json').read_text())
    rows=[]
    provisional_masks = HERE/'superseded_label2'/'ped_masks.npz'
    with np.load(provisional_masks,allow_pickle=False) as arrays:
        for entry in pairs:
            name=entry['file']
            assert all(p in ('pixel_match','byte_match') for p in provenance[name].values())
            raw=HERE/'pairs/mask'/name
            assert sha(raw)==entry['mask']['local_sha256']
            with Image.open(raw) as image:
                idx=np.array(image)
            gt=idx==label_id
            pred=arrays[Path(name).stem+'_predicted_PED']
            assert gt.shape==pred.shape==(380,570)
            rows.append(dict(file=name,eye=entry['eye'],**score(gt,pred)))

    assert len({r['eye'] for r in rows})==len(rows)==36
    with (HERE/'ped_overlap_verified_mapping.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pos=[r for r in rows if r['reference_pixels']]
    neg=[r for r in rows if not r['reference_pixels']]
    qa=[r['hd95_px'] for r in pos if r['hd95_px'] is not None]
    tp=sum(r['overlap_pixels'] for r in rows)
    pred_total=sum(r['predicted_pixels'] for r in rows)
    gt_total=sum(r['reference_pixels'] for r in rows)
    report=dict(verified_mask_label_id=label_id,code_mapping=proved,example_pixel_counts=match.tolist(),
                examples_count=len(rows), reference_positive=len(pos),reference_negative=len(neg),
                predicted_nonempty_on_positive=sum(r['predicted_pixels']>0 for r in pos),
                predicted_nonempty_on_negative=sum(r['predicted_pixels']>0 for r in neg),
                no_overlap_on_positive=sum(r['overlap_pixels']==0 for r in pos),
                positive_Dice_mean=float(np.mean([r['dice'] for r in pos])),
                positive_Dice_median=float(np.median([r['dice'] for r in pos])),
                positive_IoU_mean=float(np.mean([r['iou'] for r in pos])),
                pooled_pixel_precision=tp/pred_total,pooled_pixel_recall=tp/gt_total,
                HD95_px_median=float(np.median(qa)),HD95_n=len(qa),
                overlap_csv_SHA256=sha(HERE/'ped_overlap_verified_mapping.csv'),
                prediction_SHA256=sha(provisional_masks),
                author_examples_SHA256={name:sha(HERE/name) for name in ('author_50_6.jpg','author_50_6_mask.png')},
                model_train_overlap='UNKNOWN',no_new_predictions=True,mmc_test_read=False)
    with (HERE/'verified_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
