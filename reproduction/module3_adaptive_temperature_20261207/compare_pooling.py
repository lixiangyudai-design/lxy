"""Compare one fixed probability-pooling variant on the pinned caches."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from compare import CLASSES, HERE, MATRIX, ROOT, SCORES, SEVEN, common, digest, rebuild_base, write_csv, write_json
from score_development import CenteredMedianEvidence


def current_inputs():
    pack = common.arrays(MATRIX / 'verified_remote/development79.npz', '7b9d8d75369f8b884ed4204d3a8d0be9248abe47623363418409c7121e6f7df7')
    branch = common.branch(pack, True)
    baseline, _ = rebuild_base(branch)
    to_tensor = torch.from_numpy
    offsets = branch['offsets']
    slices = [to_tensor(branch['slice_scores'][a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
    with torch.inference_mode():
        corrected = CenteredMedianEvidence()(to_tensor(branch['mean_oct']), slices).numpy()
    oct_logits = np.where((branch['counts'] == 3)[:, None], branch['mean_oct'], corrected)
    replay = (np.stack((branch['f'], oct_logits), axis=1) * branch['g'][:, :, None]).sum(1)
    np.testing.assert_array_equal(replay, baseline)
    committed = baseline.argmax(1) != branch['single'].argmax(1)
    return pack, baseline, branch['f'], oct_logits, branch['g'], committed


def historical_inputs():
    bag = common.arrays(ROOT / 'ei_m3_flip_only_holdout122_20261123/server_results/development122_responses.npz', '166b2303b75263e72f44d95ccc950afde39764994f61f85d8a8f301f62002e34')
    common.pin(SCORES, 'f71b8e9a30a48a1fb086dd6430d238304ff43a56d52c88b50bfc7ea3133f997b')
    with np.load(SCORES, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['development_ids_ids'], bag['ids'])
        np.testing.assert_array_equal(data['development_ids_labels'], bag['labels'])
        baseline = data['development_ids_historical_module2']
    replay = (np.stack((bag['f'], bag['o']), axis=1) * bag['g'][:, :, None]).sum(1)
    np.testing.assert_array_equal(replay, bag['base'])
    committed = baseline.argmax(1) != replay.argmax(1)
    return bag, baseline, bag['f'], bag['o'], bag['g'], committed


def compare_one(cohort, inputs):
    data, baseline, cfp, oct_logits, gate, committed = inputs
    truth = data['labels']
    assert baseline.shape == cfp.shape == oct_logits.shape == (len(truth), 4)
    assert gate.shape == (len(truth), 2) and np.isfinite(gate).all() and (gate >= 0).all()
    weights = gate.astype(np.float64)
    weights /= weights.sum(1, keepdims=True)
    p_cfp = softmax(cfp.astype(np.float64), axis=1)
    p_oct = softmax(oct_logits.astype(np.float64), axis=1)
    pool = p_cfp * weights[:, :1] + p_oct * weights[:, 1:]
    np.testing.assert_allclose(pool.sum(1), 1, rtol=0, atol=1e-14)
    assert (pool > 0).all()
    disagree = p_cfp.argmax(1) != p_oct.argmax(1)
    eligible = disagree & ~committed
    scores = np.where(eligible[:, None], np.log(pool), baseline.astype(np.float64))
    np.testing.assert_array_equal(scores[~eligible], baseline[~eligible])
    metrics, classes = [], []
    baseline64 = baseline.astype(np.float64)
    for arm, values in [('M1_M2', baseline64), ('disagreement_probability_pool', scores)]:
        result, classwise, _ = common.outcomes(cohort, '110', values, truth, baseline64)
        metrics.append(dict(cohort=cohort, arm=arm,
                            **{key: result[key] for key in ('N', 'correct', *SEVEN, 'Log_Loss', 'ECE_15')},
                            corrected=result['repaired_vs_EI'], harmed=result['new_errors_vs_EI'],
                            eligible=int(eligible.sum()), changed=int((values.argmax(1) != baseline.argmax(1)).sum())))
        classes.extend(dict(arm=arm, **{key: val for key, val in row.items() if key != 'combination'}) for row in classwise)
    records = [dict(cohort=cohort, record_id=rid, truth=CLASSES[truth[i]],
                    cfp_top=CLASSES[cfp[i].argmax()], oct_top=CLASSES[oct_logits[i].argmax()],
                    committed=bool(committed[i]), eligible=bool(eligible[i]),
                    baseline_top=CLASSES[baseline[i].argmax()], pooled_top=CLASSES[scores[i].argmax()],
                    **{f'{arm}_{label}_logit':float(values[i, j]) for arm, values in [('M1_M2', baseline), ('disagreement_probability_pool', scores)]
                       for j, label in enumerate(CLASSES)})
               for i, rid in enumerate(data['ids'])]
    return metrics, classes, records


def main():
    common.pin(HERE / 'pooling_protocol.json')
    results, by_class, by_record = [], [], []
    for role, source, correct, ap in [('historical122', historical_inputs, 102, 0.8365050052133819),
                                     ('current_development79', current_inputs, 68, 0.9501978558122135)]:
        metrics, classes, records = compare_one(role, source())
        assert metrics[0]['correct'] == correct and abs(metrics[0]['mAP'] - ap) < 1e-12
        results.extend(metrics)
        by_class.extend(classes)
        by_record.extend(records)
    write_csv('pooling_metrics.csv', results)
    write_csv('pooling_per_class.csv', by_class)
    write_csv('pooling_per_record.csv', by_record)
    write_json('pooling_receipt.json', dict(model_forward=False, parameters_fitted=0, formal_test_access=False,
                                           input_sha256=common.HASHES, script_sha256=digest(Path(__file__))))
    for row in results:
        print(row)


if __name__ == '__main__':
    main()
