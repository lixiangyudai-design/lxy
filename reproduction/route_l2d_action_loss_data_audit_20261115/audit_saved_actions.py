"""Read saved arrays only. No torch import, model, loss execution or fitting."""
from pathlib import Path
import csv, hashlib, json, time
from datetime import datetime, timezone
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
CLASSES = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
START = time.perf_counter()
MANIFEST = {}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def register(p, role):
    p = Path(p)
    if p not in MANIFEST:
        MANIFEST[p] = dict(path=str(p), role=role, size=p.stat().st_size, SHA256_before=sha(p))
    return p

def readj(rel):
    p = register(ROOT / rel, 'historical source/provenance, read-only')
    return json.loads(p.read_text(encoding='utf-8-sig'))

def writej(name, value):
    p = OUT / name
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def writecsv(name, rows):
    assert rows, name
    with (OUT / name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

protocol = {
    'scope': 'L2D action responsibility/loss/data audit only; no selector implementation',
    'fixed_action0': 'PROTECTED_ANCHOR_logits',
    'fixed_action1': 'SCORES_PLUS_CLS_RAW_logits',
    'proposal_choice': 'Most recent fixed scores+CLS raw terminal; not chosen by best accuracy or new search',
    'sanity_control': 'SCORES_PLUS_CLS_SAFE_logits; existing safe scale, no refitting',
    'class_order': CLASSES,
    'exactly_one_correct': 'b1-b0 in {-1,+1}; ties have no unique 0-1 preferred action',
    'source_splits': ['fit488', 'internal122'],
    'internal122_use': 'descriptive action counts only, not fitting/selecting weights or thresholds',
    'forbidden': ['training', 'autograd', 'optimizer', 'model forward', 'DEV79', 'Test', 'new thresholds', 'new route head'],
    'created_utc': datetime.now(timezone.utc).isoformat(),
}
writej('audit_protocol.json', protocol)

screen = readj('route_score_cls_matched_screen_20261115/protocol.json')
completed = readj('route_score_cls_matched_screen_20261115/run/completed.json')
review = readj('route_score_cls_matched_screen_20261115/review/independent_review_receipt.json')
prep_receipt = readj('route_score_cls_matched_preparation_20261115/prepared/cache_and_initialization_receipt.json')
prep_review = readj('route_score_cls_matched_preparation_20261115/independent_preparation_review.json')
identity = readj('trust4conflict_ei_train_cache_identity_20261114/cache_identity_receipt.json')
contract = readj('route_preserved_gain_boundary_audit_20261115/protected_reference_contract.json')
previous_ranking = readj('tmf_relative_ranking_control_20261106/protocol.json')

for name in ['SCORES_ONLY', 'SCORES_PLUS_CLS']:
    p = register(ROOT/f'route_score_cls_matched_screen_20261115/run/{name}/terminal_raw.pt', 'checkpoint bytes hash only; never loaded/executed')
    assert MANIFEST[p]['SHA256_before'] == completed['terminals'][name]['checkpoint_SHA256']

prep_path = register(ROOT/'route_score_cls_matched_preparation_20261115/prepared/fixed_input_views_TRAIN_SOURCE_ONLY.npz', '610 TRAIN-source identity/split/anchor alignment')
assert MANIFEST[prep_path]['SHA256_before'] == screen['source_SHA256'][str(prep_path)]
with np.load(prep_path, allow_pickle=False) as z:
    prep = {k: z[k].copy() for k in ['record_ids','labels','fit_indices','internal_indices','anchor_logits']}
assert prep_receipt['class_order'] == CLASSES
assert len(prep['record_ids']) == len(set(prep['record_ids'])) == 610
assert set(prep['fit_indices']).isdisjoint(set(prep['internal_indices']))
assert set(prep['fit_indices']) | set(prep['internal_indices']) == set(range(610))

rows, classrows, summaries, alignments = [], [], {}, {}
inventory = []
for subset, idx_key, expected_n in [('fit488','fit_indices',488),('internal122','internal_indices',122)]:
    p = register(ROOT/f'route_score_cls_matched_screen_20261115/run/{subset}_predictions.npz', 'fixed historical TRAIN-source endpoint arrays; no inference')
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in ['record_ids','labels','PROTECTED_ANCHOR_logits','SCORES_PLUS_CLS_RAW_logits','SCORES_PLUS_CLS_SAFE_logits']}
    idx = prep[idx_key]
    y, ids = arrays['labels'], arrays['record_ids']
    assert len(y) == len(ids) == expected_n
    assert np.array_equal(ids, prep['record_ids'][idx])
    assert np.array_equal(y, prep['labels'][idx])
    assert np.array_equal(arrays['PROTECTED_ANCHOR_logits'], prep['anchor_logits'][idx])
    assert len(set(ids)) == expected_n
    assert ((y >= 0) & (y < 4)).all()
    for k, a in arrays.items():
        inventory.append(dict(path=str(p), key=k, shape=json.dumps(list(a.shape)), dtype=str(a.dtype), SHA256=MANIFEST[p]['SHA256_before']))
        if k.endswith('_logits'):
            assert a.shape == (expected_n,4) and np.isfinite(a).all()
    l0, l1, ls = [arrays[k] for k in ['PROTECTED_ANCHOR_logits','SCORES_PLUS_CLS_RAW_logits','SCORES_PLUS_CLS_SAFE_logits']]
    pred0, pred1, preds = [a.argmax(1) for a in [l0,l1,ls]]
    b0, b1, bs = pred0 == y, pred1 == y, preds == y
    gain = b1.astype(int) - b0.astype(int)
    assert np.array_equal(pred0, preds)
    def aggregate(mask):
        return dict(n=int(mask.sum()), action0_correct=int((mask & b0).sum()), action1_correct=int((mask & b1).sum()),
                    adopt_helpful=int((mask & (gain == 1)).sum()), adopt_harmful=int((mask & (gain == -1)).sum()),
                    both_correct=int((mask & b0 & b1).sum()), both_wrong=int((mask & ~b0 & ~b1).sum()),
                    unique_preferred_action=int((mask & (gain != 0)).sum()), ties=int((mask & (gain == 0)).sum()),
                    prediction_disagreement=int((mask & (pred0 != pred1)).sum()),
                    both_wrong_different_class=int((mask & ~b0 & ~b1 & (pred0 != pred1)).sum()),
                    oracle_union_correct_RETROSPECTIVE_ONLY=int((mask & (b0 | b1)).sum()),
                    safe_action_class_changes=int((mask & (preds != pred0)).sum()))
    summaries[subset] = aggregate(np.ones(expected_n, bool))
    assert summaries[subset]['both_correct'] + summaries[subset]['both_wrong'] + summaries[subset]['unique_preferred_action'] == expected_n
    for c, name in enumerate(CLASSES):
        classrows.append(dict(subset=subset, true_class=name, **aggregate(y == c)))
    def probs(a):
        a = a.astype(np.float64)
        e = np.exp(a - a.max(1,keepdims=True))
        return e / e.sum(1,keepdims=True)
    p0,p1,ps = [probs(a) for a in [l0,l1,ls]]
    for i in range(expected_n):
        category = 'ADOPT_HELPFUL' if gain[i] == 1 else 'ADOPT_HARMFUL_KEEP' if gain[i] == -1 else 'TIE_BOTH_CORRECT' if b0[i] else 'TIE_BOTH_WRONG'
        r = dict(subset=subset, record_id=str(ids[i]), true_label=int(y[i]), true_class=CLASSES[y[i]],
                 action0_pred=CLASSES[pred0[i]], action1_pred=CLASSES[pred1[i]], safe_pred=CLASSES[preds[i]],
                 action0_correct=int(b0[i]), action1_correct=int(b1[i]), action_gain=int(gain[i]),
                 target_action='1' if gain[i] == 1 else '0' if gain[i] == -1 else 'NO_UNIQUE_0_1_WINNER',
                 outcome=category, exactly_one_correct=bool(gain[i]),
                 prediction_disagrees=bool(pred0[i] != pred1[i]),
                 source_quality='upstream_in_sample; proposal_post_fit' if subset == 'fit488' else 'selector_internal_reused; upstream_in_sample; NOT_OOF')
        for j,c in enumerate(CLASSES):
            for tag,a,pa in [('action0',l0,p0),('action1',l1,p1),('safe',ls,ps)]:
                r[f'{tag}_logit_{c}'] = float(a[i,j])
                r[f'{tag}_prob_{c}'] = float(pa[i,j])
        rows.append(r)
    alignments[subset] = dict(ids_exact=True, labels_exact=True, anchor_logits_bitwise_exact=True,
                             unique_ids=expected_n, class_order=CLASSES, shape_finite=True,
                             raw_not_identical_to_anchor=not np.array_equal(l0,l1),
                             safe_prediction_classes_equal_anchor=bool(np.array_equal(preds,pred0)),
                             safe_max_probability_change=float(np.abs(ps-p0).max()))

assert summaries['fit488']['action0_correct'] == 451
assert summaries['fit488']['adopt_helpful'] == 12
assert summaries['fit488']['adopt_harmful'] == 14
assert summaries['internal122']['action0_correct'] == 111
assert summaries['internal122']['adopt_helpful'] == summaries['internal122']['adopt_harmful'] == 6

for p in sorted((OUT/'sources').iterdir()):
    if p.is_file(): register(p, 'official paper-linked author repository snapshot/metadata; static read only')
code = (OUT/'sources/official_losses.py').read_text()
assert 'def softmax(' in code and 'def ova(' in code
assert 'outputs[torch.where(outputs == 0.0)]' in code
caller = (OUT/'sources/official_cifar_caller.py').read_text()
assert 'n_classes = config["n_classes"] + len(expert_fns)' in caller

writecsv('action_supervision_per_record.csv', rows)
writecsv('action_outcome_by_class.csv', classrows)
writecsv('prediction_array_inventory.csv', inventory)
writej('action_data_summary.json', summaries)
writej('prediction_alignment_audit.json', alignments)
writej('loss_data_requirements.json', {
    'paper_scope':'Verma et al AISTATS2023 multi-expert L2D, representative formulation, not all L2D methods',
    'official_commit': '3f2ad6bc93afdfd250faac21225f6b55074b6cf8',
    'official_outputs': 'B x (K+J): K class outputs and J deferral outputs',
    'official_inputs': ['features x','ground truth y','aligned expert predictions m_j; correctness I[m_j=y]'],
    'fixed_action_adaptation': 'two fixed full-model predictions; NOT verbatim K+J joint classifier/rejector objective',
    'fixed_action_risk': '(1-q)*(1-b0)+q*(1-b1); gain relative to always-keep = q*(b1-b0)',
    'ties': 'no unique preferred action for zero-one risk; both-right/both-wrong still inform action-correctness calibration',
    'no_extra_clinicians_needed': 'machine action outcomes and existing diagnosis labels suffice for this adaptation',
    'original_implementation_risks': ['LogisticLoss mutates zero-valued outputs in-place to signed infinity, line62',
                                      'direct exp/log2 can overflow; no stable softplus used in line63',
                                      'softmax loss receives probabilities, OvA receives logits; do not double-normalize',
                                      'reverse expert ordering in loss and caller must match'],
    'original_code_executed': False,
    'safety_theorem_for_all_old_correct_cases': 'NOT_AVAILABLE; expected zero-one loss does not guarantee no negative flips or mAP retention',
    'source_requirements_unmet': ['full-chain training-out action supervision or fresh never-trained calibration pool',
                                'independent locked evaluation; current internal122 repeatedly reused',
                                'patient independence mapping remains UNKNOWN'],
    'not_a_universal_minimum_sample_size': True,
    'decision': 'NO_GO_AUTOMATIC_TRAINING; action definition feasible, reliable selector learnability INCONCLUSIVE',
})

for p, r in MANIFEST.items():
    r['SHA256_after'] = sha(p)
    r['unchanged'] = r['SHA256_before'] == r['SHA256_after']
    assert r['unchanged'], p
writecsv('source_manifest.csv', list(MANIFEST.values()))
writej('execution_log.json', {
    'completed_utc':datetime.now(timezone.utc).isoformat(),
    'command':'D:/python/python.exe <audit directory>/audit_saved_actions.py',
    'operations':['read pinned author code text','verify historical small checkpoint bytes hashes; not deserialize',
                  'verify610 TRAIN-source ids, labels, locked488/122split, exact anchor arrays',
                  'argmax/saved probability arithmetic only; derive action correctness and ties',
                  'classwise descriptive count; source before/after hashes'],
    'read_files':[str(p) for p in MANIFEST],
    'elapsed_analysis_seconds':time.perf_counter()-START,
    'model_forward':0, 'autograd':0, 'optimizers':0, 'parameter_updates':0,
    'GPU_jobs':0, 'DEV79_arrays_read':False, 'Test_arrays_read':False,
    'script_imports':['pathlib','csv','hashlib','json','time','datetime','numpy'],
    'stop':'Loss and data audit complete; no selector implemented or fitted',
    'prior_manual_reads':'Same bounded sources/protocols as manifest; directory listing only for known audit and preparation directories; no global scan',
    'source_downloads':'GitHub API commit and listings, fixed commit raw README/loss/caller only; no model/data download or code execution',
    'paper_read':'PMLR HTML/PDF through browser read tool, equations1/2/4/5/6 and Appendix multi-expert OvA',
})
print(json.dumps(dict(summary=summaries, by_class=classrows, input_files=len(MANIFEST)),ensure_ascii=True,indent=2))
