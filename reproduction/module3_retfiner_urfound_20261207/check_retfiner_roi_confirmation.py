"""Check an existing regional OCT readout on the locked RetFiner PCV/wet flips."""

import numpy as np

from calibrate_for_corrections import read_csv
from evaluate_validation import CLASSES, HERE, REPRO, SEVEN, common, csv_write, digest, read_json, write_json


def read_region_scores(role, group):
    ids = [row['record_id'] for row in group]
    if role == 'historical122':
        root = REPRO / 'module3_ped_roi_vs_mirror_20261201'
        receipt = common.read(root / 'comparison_receipt.json')
        assert not receipt['official_test_read']
        region = common.arrays(root / 'predictions.npz', receipt['predictions_SHA256'])
        np.testing.assert_array_equal(ids, region['development_ids_ids'])
        np.testing.assert_array_equal([CLASSES.index(row['truth']) for row in group], region['development_ids_labels'])
        return region['development_ids_MIRAGE_PED_box'], region['development_ids_has_box'], None
    root = REPRO / 'module3_ped_readout_current_m12_dev79_20261201'
    receipt = common.read(root / 'frozen_export_receipt.json')
    assert not receipt['test_access'] and receipt['weights_before'] == receipt['weights_after']
    assert receipt['head_sha256'] == digest(REPRO / 'module3_ped_roi_vs_mirror_20261201' / 'MIRAGE_PED_box_head.npz')
    region = common.arrays(root / 'development79_ped_logits.npz', receipt['output_sha256'])
    np.testing.assert_array_equal(ids, region['ids'])
    slices = [sorted(rid.split(',', 1)[1].split()) for rid in ids]
    np.testing.assert_array_equal(np.diff(region['offsets']), [len(group) for group in slices])
    np.testing.assert_array_equal(region['paths'], [path for bag in slices for path in bag])
    return region['scores'], region['with_box'], region['offsets']


def main():
    earlier = read_json(HERE / 'confidence_veto_receipt.json')
    assert not earlier['formal_test_access']
    common.pin(HERE / 'confidence_veto_scores.csv', earlier['sha256']['confidence_veto_scores.csv'])
    common.pin(HERE / 'confidence_veto_metrics.csv', earlier['sha256']['confidence_veto_metrics.csv'])
    write_json('roi_confirmation_protocol.json', dict(rule='On a locked 48% RetFiner flip between PCV and wet AMD, accept only when a PED candidate box exists and the frozen region head ranks the proposed class above the original class. Otherwise keep the unfused baseline logits for that case. Preserve the 48% output elsewhere.',
        comparison=['unfused baseline', 'locked 48% blend', 'regional confirmation'], tuning=False, formal_test=False,
        roi_meaning='Automatically detected candidate location with frozen MIRAGE scores; pathology-level identity and boundaries unverified'))
    outputs = read_csv('confidence_veto_scores.csv')
    old = {(row['cohort'], row['arm']): row for row in read_csv('confidence_veto_metrics.csv')}
    all_metrics, case_rows = [], []
    for role in ('historical122', 'current_development79'):
        group = [row for row in outputs if row['cohort'] == role]
        true = np.array([CLASSES.index(row['truth']) for row in group])
        base, mixture = (np.array([[float(row[f'{arm}_{name}']) for name in CLASSES] for row in group])
                         for arm in ('M1_M2', 'correction_calibrated'))
        roi, present, offsets = read_region_scores(role, group)
        assert roi.shape == base.shape and np.isfinite(roi).all()
        source, proposed = base.argmax(1), mixture.argmax(1)
        pair_flip = (source != proposed) & np.isin(source, (2, 3)) & np.isin(proposed, (2, 3))
        index = np.arange(len(group))
        margin = roi[index, proposed] - roi[index, source]
        veto = pair_flip & (~present | (margin <= 0))
        output = np.where(veto[:, None], base, mixture)
        np.testing.assert_array_equal(output[~veto], mixture[~veto])
        np.testing.assert_array_equal(output[veto], base[veto])
        repairs = (source != true) & (proposed == true)
        harms = (source == true) & (proposed != true)
        counts = (np.diff(offsets) if offsets is not None else
                  np.array([len(row['record_id'].split(',',1)[1].split()) for row in group]))
        for i in np.flatnonzero(source != proposed):
            case_rows.append(dict(cohort=role, record_id=group[i]['record_id'], truth=CLASSES[true[i]],
                original=CLASSES[source[i]], proposed=CLASSES[proposed[i]], slices=int(counts[i]),
                pair_flip=bool(pair_flip[i]), roi_present=bool(present[i]), roi_margin=float(margin[i]) if present[i] else '',
                outcome='repair' if repairs[i] else 'harm' if harms[i] else 'wrong_to_wrong', vetoed=bool(veto[i])))
        for name, scores in [('M1_M2', base), ('correction_calibrated', mixture), ('region_confirmation', output)]:
            evaluation, _, _ = common.outcomes(role, '110', scores, true, base)
            if name != 'region_confirmation':
                assert all(abs(float(old[(role, name)][key])-evaluation[key]) < 1e-12 for key in SEVEN)
            all_metrics.append(dict(cohort=role, arm=name, **{k: evaluation[k] for k in ('N','correct',*SEVEN,'PCV_recall',
                'wet_recall','PCV_to_wet','wet_to_PCV')}, corrected=evaluation['repaired_vs_EI'], harmed=evaluation['new_errors_vs_EI'],
                pair_flips=int(pair_flip.sum()), pair_flips_with_roi=int((pair_flip & present).sum()),
                veto_repairs=int((veto & repairs).sum()) if name == 'region_confirmation' else 0,
                veto_harms=int((veto & harms).sum()) if name == 'region_confirmation' else 0))
    csv_write('roi_confirmation_metrics.csv', all_metrics)
    csv_write('roi_confirmation_cases.csv', case_rows)
    write_json('roi_confirmation_receipt.json', dict(source_sha256=common.HASHES, new_forward=False, fit=False,
        formal_test_access=False, protocol_sha256=digest(HERE / 'roi_confirmation_protocol.json')))


if __name__ == '__main__':
    main()
