"""Audit OCT region geometry and slice-removal sensitivity of RetFiner PCV-to-wet proposals."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image
import torch

from extract_validation import IMAGE_ROOT, state_digest
from upstream_vit import vit_base_patch16
from calibrate_for_corrections import read_csv
from evaluate_validation import CLASSES, HERE, REPRO, SCORES, SEVEN, common, csv_write, digest, mix, write_json
from check_retfiner_flip_confidence import calibration_scores
from check_retfiner_roi_confirmation import read_region_scores


PCV, WET = 2, 3


def load_inputs():
    roi = REPRO / 'module3_ped_roi_vs_mirror_20261201'
    dev = REPRO / 'module3_ped_readout_current_m12_dev79_20261201'
    historical_boxes = common.pin(roi / 'boxes.jsonl', common.read(roi / 'boxes_receipt.json')['boxes_SHA256'])
    dev_boxes = common.read(dev / 'boxes.json', common.read(dev / 'frozen_export_receipt.json')['boxes_sha256'])['boxes']
    historical_images = common.read(REPRO / 'module3_mirage_matched_readout_20261130/extraction_receipt.json')['input_SHA256']
    prior_boxes = [json.loads(line) for line in historical_boxes.read_text().splitlines()]
    boxes = {row['path']: dict(row, sha256=historical_images[row['path']]) for row in prior_boxes}
    for row in dev_boxes:
        boxes[row['path']] = row
    b, e, labels, weight = calibration_scores()
    assert weight == .48
    pack = common.arrays(HERE / 'validation_features.npz', common.read(HERE / 'validation_extraction_receipt.json')['features_sha256'])
    with np.load(SCORES, allow_pickle=False) as history:
        cal_ids = pack['ids'][pack['split'] == 'calibration_ids']
        np.testing.assert_array_equal(cal_ids, history['calibration_ids_ids'])
    c = [dict(record_id=rid, truth=CLASSES[truth]) for rid, truth in zip(cal_ids, labels)]
    old = common.arrays(roi / 'predictions.npz', common.read(roi / 'comparison_receipt.json')['predictions_SHA256'])
    np.testing.assert_array_equal(cal_ids, old['calibration_ids_ids'])
    np.testing.assert_array_equal(labels, old['calibration_ids_labels'])
    inputs = [('calibration97','calibration_ids', c, b, e, labels,
               old['calibration_ids_MIRAGE_PED_box'], old['calibration_ids_has_box'])]
    records = read_csv('validation_per_record.csv')
    for cohort, key in [('historical122','development_ids'), ('current_development79','current_development79')]:
        rows = [row for row in records if row['cohort'] == cohort]
        case_rows = [dict(record_id=row['id'], truth=row['truth']) for row in rows]
        base, extra = (np.array([[float(row[f'{arm}_{c}']) for c in CLASSES] for row in rows])
                       for arm in ('M1_M2','RetFiner_readout'))
        region, present, _ = read_region_scores(cohort, case_rows)
        inputs.append((cohort,key,case_rows,base,extra,np.array([CLASSES.index(x['truth']) for x in rows]),region,present))
    return inputs, pack, boxes, weight


def prepare(inputs, pack, boxes, weight):
    cohort, key, rows, base, extra, y, region, present = inputs
    ids = [row['record_id'] for row in rows]
    idx = np.flatnonzero(pack['split'] == key)
    np.testing.assert_array_equal(pack['ids'][idx], ids)
    np.testing.assert_array_equal(pack['labels'][idx], y)
    blended = mix(base, extra, weight)
    orig, proposed = base.argmax(1), blended.argmax(1)
    pair = (orig != proposed) & np.isin(orig, (PCV,WET)) & np.isin(proposed, (PCV,WET))
    roi_margin = region[np.arange(len(ids)),proposed] - region[np.arange(len(ids)),orig]
    roi_veto = pair & (~present | (roi_margin <= 0))
    baseline_region = np.where(roi_veto[:, None], base, blended)
    shortlist = ((orig == PCV) & ((extra.argmax(1) == WET) | (proposed == WET)))
    selected = []
    for i in np.flatnonzero(shortlist):
        a, b = pack['offsets'][idx[i]:idx[i]+2]
        names = pack['paths'][a:b].tolist()
        assert names == sorted(ids[i].split(',',1)[1].split()) and all(name in boxes for name in names)
        assert present[i] == any(boxes[name]['candidate'] is not None for name in names)
        selected.append((i, idx[i], names))
    return (cohort,ids,base,extra,y,blended,baseline_region,selected)


def frozen_features(names, boxes):
    receipt = common.read(HERE/'validation_extraction_receipt.json')
    model_path = common.pin(HERE/'RetFiner_UrFound.pth', receipt['checkpoint_sha256'])
    common.pin(HERE/'upstream_vit.py', receipt['source_sha256'])
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    for key in ('head.weight','head.bias'):
        state.pop(key)
    model = vit_base_patch16(img_size=224,num_classes=0,representation_method='cls_token').eval().requires_grad_(False)
    model.load_state_dict(state,strict=True)
    del state
    before = state_digest(model)
    assert before == receipt['state_before_and_after']
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model.to('cuda')
    mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    output = []
    root = IMAGE_ROOT.resolve(strict=True)
    with torch.inference_mode():
        for start in range(0,len(names),16):
            images = []
            for name in names[start:start+16]:
                path = (root/name).resolve(strict=True)
                assert path.is_relative_to(root) and digest(path) == boxes[name]['sha256']
                with Image.open(path) as img:
                    images.append(np.asarray(img.resize((224,224),Image.Resampling.BILINEAR).convert('L')))
            x = torch.from_numpy(np.stack(images)[:,None]).to(device='cuda',dtype=torch.float32)/255.
            block = model.forward_features((x-mean)/std).cpu().numpy()
            assert block.shape == (len(images),768) and np.isfinite(block).all()
            output.append(block)
    assert state_digest(model) == before and not any(p.grad is not None for p in model.parameters())
    return dict(zip(names,np.concatenate(output)))


def evaluate(data, pack, boxes, featured, head, weight):
    cohort, ids, base, extra, y, blended, region, selected = data
    output = region.copy()
    cases, slices = [], []
    mean_diffs = []
    for i, j, names in selected:
        feats = np.stack([featured[name] for name in names])
        full = feats.mean(0)
        np.testing.assert_allclose(full,pack['features'][j],rtol=5e-5,atol=5e-5)
        mean_diffs.append(float(np.max(np.abs(full-pack['features'][j]))))

        def head_score(x):
            return ((x.astype(np.float64)-head['scaler_mean'])/head['scaler_scale']) @ head['coef'].T + head['intercept']

        full_new = head_score(full)
        np.testing.assert_allclose(full_new,extra[i],rtol=5e-5,atol=5e-5)
        assert full_new.argmax() == extra[i].argmax()
        omitted = [np.delete(feats,k,axis=0).mean(0) for k in range(len(names))] if len(names)>1 else []
        # All original modalities and the existing region decision remain frozen.
        omission_pred = [int(mix(base[i:i+1],head_score(row)[None],weight).argmax(1)[0]) for row in omitted]
        accepted = region[i].argmax() == WET
        veto = bool(accepted and omitted and any(label != WET for label in omission_pred))
        if veto:
            output[i] = base[i]
        outcome = 'repair' if y[i]==WET else 'harm' if y[i]==PCV else 'wrong_to_wrong'
        cases.append(dict(cohort=cohort,record_id=ids[i],true_class=CLASSES[y[i]],oct_count=len(names),
            blended_wet=bool(blended[i].argmax()==WET),roi_accepted=bool(accepted),label_if_changed=outcome,
            all_deletions_keep_wet=all(label==WET for label in omission_pred) if omitted else '',veto=veto))
        margins = head_score(feats)
        for k,name in enumerate(names):
            meta=boxes[name]
            h,_=meta['shape']
            box=meta['candidate']
            width,height=(box[2]-box[0],box[3]-box[1]) if box is not None else (None,None)
            slices.append(dict(cohort=cohort,record_id=ids[i],slice=k,roi_present=box is not None,
                roi_height_fraction=float(height/h) if box is not None else '', roi_height_width=float(height/width) if box is not None else '',
                retfiner_wet_minus_pcv=float(margins[k,WET]-margins[k,PCV]),
                prediction_if_removed=CLASSES[omission_pred[k]] if omitted else ''))
    totals=[]
    for arm,z in [('M1_M2',base),('original_region',region),('slice_robust_region',output)]:
        values,_,_=common.outcomes(cohort,'110',z,y,base)
        totals.append(dict(cohort=cohort,arm=arm,**{k:values[k] for k in ('N','correct',*SEVEN,'PCV_recall','wet_recall')},
            corrected=values['repaired_vs_EI'],harmed=values['new_errors_vs_EI']))
    return totals,cases,slices,max(mean_diffs)


def main():
    start=monotonic()
    common.pin(HERE/'slice_consistency_protocol.json')
    inputs, pack, boxes, weight = load_inputs()
    sets=[prepare(item,pack,boxes,weight) for item in inputs]
    names=list(dict.fromkeys(name for data in sets for _,_,paths in data[-1] for name in paths))
    featured=frozen_features(names,boxes)
    head=common.arrays(HERE/'validation_readout.npz',common.read(HERE/'validation_sealed_fit.json')['head_sha256'])
    metrics,cases,slices,errors=[],[],[],[]
    prior={(x['cohort'],x['arm']):x for x in read_csv('roi_confirmation_metrics.csv')}
    for data in sets:
        result,case,per_slice,err=evaluate(data,pack,boxes,featured,head,weight)
        if data[0] != 'calibration97':
            for row,arm in zip(result,('M1_M2','region_confirmation')):
                assert all(abs(row[k]-float(prior[(data[0],arm)][k]))<1e-12 for k in SEVEN)
        metrics.extend(result)
        cases.extend(case)
        slices.extend(per_slice)
        errors.append(err)
    csv_write('slice_consistency_metrics.csv',metrics)
    csv_write('slice_consistency_cases.csv',cases)
    csv_write('slice_consistency_slices.csv',slices)
    write_json('slice_consistency_receipt.json',dict(formal_test_access=False,fitted_parameters=0,records=len(cases),
        unique_slices=len(names),max_full_feature_difference=max(errors),elapsed_seconds=monotonic()-start,sha256=common.HASHES))


if __name__ == '__main__':
    main()
