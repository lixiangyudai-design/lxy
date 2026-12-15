"""Quantify PED mask localization against the published AMD-SD reference."""
import csv
import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from fetch_reference import fetch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'module3_oct_ped_localization_20261130'
spec = importlib.util.spec_from_file_location('frozen_ped_probe', PRIOR / 'probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
KAGGLE = 'https://www.kaggle.com/api/v1/datasets/download/gaoweihao/amd-sd/'


def compare_published(record):
    filenames = dict(image='images', mask='masks')
    matches = {}
    for key, folder in filenames.items():
        local = HERE / 'pairs' / key / record['file']
        expected = record[key]['local_sha256']
        assert probe.digest(local) == expected, local
        link = KAGGLE + quote(f'{folder}/{record["file"]}', safe='')
        try:
            data, _ = fetch(link)
            matches[key] = 'byte_match' if local.read_bytes() == data else 'byte_different'
            if matches[key] == 'byte_different':
                a = cv2.imdecode(np.frombuffer(data,dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                b = cv2.imdecode(np.fromfile(local,dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if a is not None and np.array_equal(a,b):
                    matches[key] = 'pixel_match'
        except (HTTPError, OSError) as exc:
            matches[key] = f'failed:{type(exc).__name__}:{getattr(exc,"code","")}'
    return record['file'], matches


def get_summary(rows):
    fp = sum(x['prediction_present'] and not x['reference_present'] for x in rows)
    tn = sum(not x['prediction_present'] and not x['reference_present'] for x in rows)
    tp = sum(x['prediction_present'] and x['reference_present'] for x in rows)
    fn = sum(not x['prediction_present'] and x['reference_present'] for x in rows)
    positive = [r for r in rows if r['reference_present']]
    vals = lambda k: [r[k] for r in positive if r[k] is not None]
    med = lambda k: float(np.median(vals(k))) if vals(k) else None
    mean = lambda k: float(np.mean(vals(k))) if vals(k) else None
    return dict(rows=len(rows),reference_positive=len(positive),reference_negative=len(rows)-len(positive),
                positive_detection=tp,missed_positives=fn,false_nonempty=fp,true_empty=tn,
                no_overlap_on_positive=sum(r['shared_pixels']==0 for r in positive),
                positive_Dice_mean=mean('dice'),positive_Dice_median=med('dice'),
                positive_IoU_mean=mean('iou'),positive_pixel_precision_mean=mean('pixel_precision'),
                positive_pixel_recall_mean=mean('pixel_recall'),
                both_nonempty_HD95_median_px=med('hd95_px'),annotated_positive_regions=vals('reference_pixels'))


def main():
    started = time.monotonic()
    sources = json.loads((HERE/'reference_manifest.json').read_text())['records']
    assert len(sources) == 36 and len({r['eye'] for r in sources}) == 36
    previous = json.loads((PRIOR/'receipt.json').read_text())
    for name, expected in previous['source_SHA256'].items():
        assert probe.digest(PRIOR/name) == expected, name
    assert '[2]---PED' in json.loads((HERE/'kaggle_metadata.json').read_text())['descriptionNullable']
    with ThreadPoolExecutor(max_workers=10) as pool:
        provenance = dict(pool.map(compare_published, sources))
    with (HERE/'publication_comparison.json').open('x',encoding='utf-8') as f:
        json.dump(provenance,f,indent=2)
    qualified = [record for record in sources if all(a in {'byte_match','pixel_match'}
                for a in provenance[record['file']].values())]
    assert qualified, 'No independently cross-verified image-mask pairs'
    print(f'{len(qualified)}/36 pairs verified against the author distribution',flush=True)
    worker = probe.CudaWorker(Path('D:/anaconda3/python.exe'))
    assert worker.metadata['before'] == previous['before']
    rows, masks = [], {}
    for entry in qualified:
        name = entry['file']
        read = lambda k, flag: cv2.imdecode(np.fromfile(HERE/'pairs'/k/name,dtype=np.uint8),flag)
        image = read('image',cv2.IMREAD_GRAYSCALE)
        label = read('mask',cv2.IMREAD_UNCHANGED)
        assert image.shape == label.shape == (380,570) and np.isin(label,np.arange(6)).all()
        gt = label == 2
        layers,f, _ = probe.segment(image,lambda im:worker.predict(0,im),lambda im:worker.predict(1,im))
        out = f == 3
        assert out.shape == gt.shape
        a,b,c = map(int,(gt.sum(),out.sum(),(gt&out).sum()))
        d = {}
        if a and b:
            u, v = gt ^ binary_erosion(gt), out ^ binary_erosion(out)
            uv, vu = distance_transform_edt(~v)[u], distance_transform_edt(~u)[v]
            d['hd95_px'] = float(max(np.quantile(uv,0.95),np.quantile(vu,0.95)))
        else:
            d['hd95_px'] = None
        rows.append(dict(file=name,eye_id=entry['eye'],reference_present=bool(a),prediction_present=bool(b),
                         reference_pixels=a,predicted_pixels=b,shared_pixels=c,
                         dice=2*c/(a+b) if a+b else None,
                         iou=c/(a+b-c) if a+b else None,
                         pixel_precision=c/b if b else None,pixel_recall=c/a if a else None,**d))
        masks[name[:-4]+'_reference_PED']=gt
        masks[name[:-4]+'_predicted_PED']=out
    runtime = worker.finish()
    assert previous['before'] == runtime['before'] == runtime['after']
    with (HERE/'ped_overlap.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (HERE/'ped_masks.npz').open('xb') as f:
        np.savez_compressed(f,**masks)
    result = dict(summary=get_summary(rows),planned_count=36,qualified_count=len(qualified),
                  weight_training_data_independence='UNVERIFIED',tentative_only=True,
                  evaluation='1 central available slice per eye; descriptive, group does not establish patient independence',
                  hd95_units='pixels; pairs with both reference and predicted PED nonempty',
                  mmc_test_access=False,fit=False,ensemble_or_threshold_search=False,
                  source_kaggle='gaoweihao/amd-sd',kaggle_PED_label=2,model_PED_label=3,
                  elapsed_seconds=time.monotonic()-started,runtime=runtime)
    with (HERE/'receipt.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
