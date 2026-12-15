"""Evaluate the sealed residual on the current formal Test once its native CLS is present."""

import argparse
import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
DEV = REPRO / 'module3_ped_readout_current_m12_dev79_20261201'
HISTORICAL = REPRO / 'module3_baseline_conditioned_residual122_20261201'
ARCHIVE = REPRO / 'ei_current_m12_previous_m3_20261130'
sys.path.insert(0, str(DEV))
from score_development import CLASSES, MATRIX, apply_proposal, common, rebuild_base

# The historical fitter imports its own evaluate module. Share the already loaded
# frozen Patch and writeback interfaces through the existing scoring helpers.
MATCH = importlib.util.spec_from_file_location('archived_matched_kernel',
    REPRO / 'module3_paired_upstream_seen_vs_unseen_20261201/compare.py')
matched = importlib.util.module_from_spec(MATCH)
MATCH.loader.exec_module(matched)

ROLE = 'formal_test79'
CANDIDATE = 'baseline_conditioned_residual'
SEVEN = ('Accuracy', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'mAP', 'mAUC', 'mS2')


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def save(path, data):
    with path.open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def locked_heads():
    fixed = common.read(HISTORICAL / 'fit_sealed.json', '7d26aa374c68ccbf4ace88825654ca991944d4656495782cf4a7067796c40aa1')
    assert fixed['fitted_before_opening_holdout_scores']
    global_head = common.arrays(REPRO / 'module3_mirage_matched_readout_20261130/EI_OCT_linear.npz',
                                '7251b47d5ec94608046f45922646493c9f85c143386f69a13f393a2dcbf84323')
    _, old = common.verify_sources()
    return old, global_head, fixed['params'][CANDIDATE]


def proposal(bag, base, features, old, global_head, new):
    assert features.shape == (len(base),768) and np.isfinite(features).all()
    cls_logits = ((features.astype(np.float64)-global_head['center'])/global_head['scale']) @ global_head['coefficient'].T + global_head['intercept']
    patch_scores = matched.residual(matched.features(bag), old)
    inputs = np.column_stack((patch_scores, cls_logits[:,2]-cls_logits[:,3]))
    delta = matched.residual(inputs, new)
    adjusted, _, _ = matched.reference.original.apply(base, delta)
    flip = adjusted.argmax(1) != base.argmax(1)
    return np.where(flip[:,None],adjusted,base.astype(np.float64)), inputs, delta


def check_historical(heads):
    raw = common.arrays(REPRO / 'ei_oct_cross_layer_cls_20261119/server_results/cuda_run/held122.npz',
                        'fe51fed743b915d331cb6392f3be8504f0e69fc3471c909c7fe95edd684b13b8')
    bag = common.arrays(REPRO / 'ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz',
                        '166b2303b75263e72f44d95ccc950afde39764994f61f85d8a8f301f62002e34')
    known = rows(common.pin(HISTORICAL / 'per_record.csv', '8727da3cacf7a276b349afc626af57f1016fea295bc317ac5f5d50d0af7b827b'))
    assert raw['ids'].tolist() == bag['ids'].tolist() == [row['record_id'] for row in known]
    base = np.array([[float(row[f'baseline_M12_{c}_logit']) for c in CLASSES] for row in known])
    commit = np.array([row['m2_committed'] == 'True' for row in known])
    candidate, signals, delta = proposal(bag, base, raw['final_cls'], *heads)
    result, confirmed, applied = apply_proposal(base,candidate,bag,commit)
    np.testing.assert_allclose(signals, [[float(row['patch_signal']),float(row['global_oct_signal'])] for row in known], rtol=0, atol=1e-12)
    np.testing.assert_allclose(delta, [float(row[f'{CANDIDATE}_residual']) for row in known],rtol=0,atol=1e-12)
    np.testing.assert_allclose(result, [[float(row[f'{CANDIDATE}_{c}_logit']) for c in CLASSES] for row in known],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(confirmed,[row[f'{CANDIDATE}_confirmed']=='True' for row in known])
    np.testing.assert_array_equal(applied,[row[f'{CANDIDATE}_applied']=='True' for row in known])


def run(exported, export_receipt, heads):
    # Export receipt is written by the pinned archived model setup after weight-state checks.
    metadata = common.read(export_receipt)
    assert metadata['model_state_unchanged'] and metadata['optimizer_updates'] == 0
    matrix_plan = common.read(MATRIX / 'matrix_protocol.json', '24e1a5d6b0627d4fd63c066700f6a036648a0e8905e76c590e70c0eea0829b5b')
    m1_protocol = common.read(common.M1 / 'test_protocol.json', matrix_plan['module1_protocol_SHA256'])
    assert all(m1_protocol[key] in metadata['source_SHA256'].values() for key in ('base_checkpoint_SHA256','adapter_SHA256','rank_adapter_SHA256'))
    fresh = common.arrays(exported, metadata['exports'][ROLE]['SHA256'])
    pack = common.arrays(MATRIX / 'verified_remote/formal_test79.npz', '617ce366e56c1b8b23ae40b07cf90470c3f99cb7decafb5da789d328bf2dcf8e')
    branch = common.branch(pack, True)
    for key in ('ids','labels','counts','offsets','m1_single','m1_eligible','m1_switched'):
        np.testing.assert_array_equal(fresh[key],pack[key])
    for key in ('f','mean_oct','g','slice_scores','maps'):
        np.testing.assert_array_equal(fresh[key],branch[key])
    previous = [r for r in rows(common.pin(ARCHIVE/'per_record.csv','2247ea6ac7dfc4f84eaf84e9076c220dbe7c302d7a9e27ab383c5b218b036047')) if r['split']==ROLE]
    y = pack['labels']
    assert pack['ids'].tolist()==[r['record_id'] for r in previous]
    assert [CLASSES[k] for k in y]==[r['truth'] for r in previous]
    base, commit = rebuild_base(branch)
    old_candidate = common.candidate(branch,base,heads[0])[0]['flip_only']
    old, _, _ = apply_proposal(base,old_candidate,branch,commit)
    references = [('original_EI',pack['plain_single']),('current_M1_M2',base),('current_M1_M2_previous_M3',old)]
    for name, values in references:
        np.testing.assert_array_equal(values,[[float(r[f'{name}_{c}_logit']) for c in CLASSES] for r in previous])
    candidate, signals, delta = proposal(branch,base,fresh['oct_mean_cls'],*heads)
    new, confirmed, applied = apply_proposal(base,candidate,branch,commit)
    models = [*references,(CANDIDATE,new)]
    table = []
    for name, scores in models:
        record, _, _ = common.outcomes(ROLE,'110',scores,y,base)
        prediction = scores.argmax(1)
        previously_right = old.argmax(1) == y
        table.append(dict(variant=name,**{key:record[key] for key in ('N','correct',*SEVEN,'PCV_to_wet','wet_to_PCV')},
                          repaired_vs_M12=record['repaired_vs_EI'], new_errors_vs_M12=record['new_errors_vs_EI'],
                          repaired_vs_old=int((~previously_right & (prediction == y)).sum()),
                          new_errors_vs_old=int((previously_right & (prediction != y)).sum())))
    details = []
    for i, rid in enumerate(pack['ids']):
        details.append(dict(record_id=str(rid),truth=CLASSES[y[i]],proposal=CLASSES[candidate[i].argmax()],
                            confirmed=bool(confirmed[i]),applied=bool(applied[i]),patch_signal=float(signals[i,0]),
                            global_oct_signal=float(signals[i,1]),residual=float(delta[i]),
                            **{name+'_pred':CLASSES[s[i].argmax()] for name,s in models},
                            **{name+'_'+c+'_logit':float(s[i,k]) for name,s in models for k,c in enumerate(CLASSES)}))
    save(HERE/'metrics.csv',table)
    save(HERE/'per_record.csv',details)
    print(table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true')
    args = parser.parse_args()
    heads = locked_heads()
    check_historical(heads)
    if args.self_check:
        print('Historical122 frozen scores, confirmation and final outputs reproduced.')
    else:
        run(HERE/'formal_test79_cls.npz',HERE/'completed.json',heads)
