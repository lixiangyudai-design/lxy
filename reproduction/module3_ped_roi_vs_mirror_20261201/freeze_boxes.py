"""Run the frozen author segmentation to recover original-coordinate PED boxes."""
import csv
import importlib.util
import json
from pathlib import Path
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'module3_mirage_matched_readout_20261130'
PREV=HERE.parent/'module3_oct_ped_localization_20261130'
spec=importlib.util.spec_from_file_location('frozen_ped_probe',PREV/'probe.py')
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def main(root):
    start=time.monotonic()
    source=json.loads((BASE/'extraction_receipt.json').read_text())
    segmentation=json.loads((PREV/'receipt.json').read_text())
    assert probe.digest(BASE/'mirage_embeddings.npz')==source['output_SHA256']
    for name,expected in segmentation['source_SHA256'].items():
        assert probe.digest(PREV/name)==expected, name
    with np.load(BASE/'mirage_embeddings.npz',allow_pickle=False) as cached:
        paths=cached['paths'].tolist()
    with (PREV/'localization.csv').open(encoding='utf-8-sig') as f:
        replay={r['oct_path']:r['sample'] for r in csv.DictReader(f)}
    with np.load(PREV/'masks_original_resolution.npz',allow_pickle=False) as f:
        masks={name:f[tag+'_fluids'] for name,tag in replay.items()}
    assert len(paths)==len(set(paths))==950 and len(masks)==24 and set(masks)<=set(paths)
    worker=probe.CudaWorker(Path('D:/anaconda3/python.exe'))
    assert worker.metadata['before']==segmentation['before']
    out=[]
    root=root.resolve(strict=True)
    with (HERE/'boxes.jsonl').open('x',encoding='utf-8') as rows:
        for i,name in enumerate(paths,1):
            path=(root/name).resolve(strict=True)
            assert path.is_relative_to(root) and probe.digest(path)==source['input_SHA256'][name]
            image=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
            assert image.ndim==2
            _,fluid,_=probe.segment(image,lambda im:worker.predict(0,im),lambda im:worker.predict(1,im))
            if name in masks:
                np.testing.assert_array_equal(fluid,masks[name],err_msg=name)
            ped=(fluid==3).astype(np.uint8)
            h,w=ped.shape
            n,_,stats,_=cv2.connectedComponentsWithStats(ped,connectivity=8)
            if n>1:
                x,y,bw,bh,area=map(int,stats[1:][stats[1:,cv2.CC_STAT_AREA].argmax()])
                assert x+bw<=w and y+bh<=h
                cand=[x,y,x+bw,y+bh]
                mirror=[w-(x+bw),y,w-x,y+bh]
            else:
                cand=mirror=None
                area=0
            row=dict(path=name,shape=[h,w],candidate=cand,mirror=mirror,area=area)
            rows.write(json.dumps(row)+'\n')
            out.append(row)
            if i%100==0 or i==len(paths):
                rows.flush()
                print(f'PED geometry {i}/{len(paths)}',flush=True)
    runtime=worker.finish()
    assert runtime['before']==runtime['after']==segmentation['before']
    receipt=dict(runtime=runtime,seconds=time.monotonic()-start,segments=len(out),replayed_masks=len(masks),
                 found_boxes=sum(r['candidate'] is not None for r in out),
                 boxes_SHA256=probe.digest(HERE/'boxes.jsonl'),no_test=True)
    with (HERE/'boxes_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
