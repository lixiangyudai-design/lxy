"""CPU-only audit of recorded validation predictions, without model inference."""
import ast
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from single_label_metrics import evaluate, CLASS_NAMES

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SCREEN = ROOT/'reproduction/demo_paired_screen_20261022'
DATA = SCREEN/'verified_download'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, value):
    with p.open('x', encoding='utf8') as f: json.dump(value, f, ensure_ascii=False, indent=2)

manifest = read(DATA/'prepare/source_manifest.json')
for name in ['screen.py', 'screen_heads.py', 'run_phase.py', 'protocol.json']:
    remote = '/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_paired_screen_20261022/'+name
    assert sha(SCREEN/name) == manifest[remote]
mapping_file = ROOT/'datasplit/mapping_mmc-amd.json'
assert sha(mapping_file) == manifest['/root/autodl-tmp/ei_reproduction_20261017/code/datasplit/mapping_mmc-amd.json']
assert read(mapping_file) == {name:i for i,name in enumerate(CLASS_NAMES)}
base = np.load(DATA/'prepare/baseline_validation.npz', allow_pickle=False)
history = np.load(ROOT/'reproduction/fusion_gradient_preparation_20261021/baseline_validation.npz', allow_pickle=False)
for key in ['ids', 'labels', 'scores']: assert np.array_equal(base[key], history[key])
assert len(base['ids']) == len(set(base['ids'].tolist())) == 79
meta = torch.load(DATA/'cache/metadata.pt', map_location='cpu', weights_only=True)
assert meta['val']['ids'] == base['ids'].tolist()
assert np.array_equal(meta['val']['labels'].numpy(), base['labels'])
assert not set(meta['train']['ids']) & set(meta['val']['ids'])
baseline = evaluate(base['scores'], base['labels'])
old = read(SCREEN/'independent_verification.json')
for k,v in old['baseline'].items():
    assert np.allclose(v, baseline['metrics']['raw'][k], rtol=0, atol=1e-12), k
arms = {}; flat = []
for arm in ['plain', 'demo']:
    rows = []
    for step in range(0,1471,147):
        path = DATA/f'run/{arm}/validation_step{step:04d}.npz'
        a = np.load(path, allow_pickle=False)
        assert np.array_equal(a['ids'], base['ids']) and np.array_equal(a['labels'], base['labels'])
        row = dict(iteration=step, **evaluate(a['scores'], a['labels']))
        previous = read(path.with_suffix('.json'))
        for k,v in previous['metrics'].items():
            assert np.allclose(v, row['metrics']['raw'][k], rtol=0, atol=1e-12), (arm,step,k)
        rows.append(row)
        for convention in ['raw','softmax']:
            m = row['metrics'][convention]
            flat.append(dict(arm=arm,iteration=step,score_convention=convention,
                **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
    raw_best = max(rows, key=lambda r:r['metrics']['raw']['mAP'])
    probability_best = max(rows, key=lambda r:r['metrics']['softmax']['mAP'])
    assert raw_best['iteration'] == old['best'][arm]['iteration']
    arms[arm] = dict(rows=rows, original_raw_selected=raw_best,
        softmax_reanalysis_selected=probability_best, final=rows[-1])

tree = ast.parse((SCREEN/'screen.py').read_text())
loader_calls=[]
for node in ast.walk(tree):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='build_dataloader':
        loader_calls.append(node.args[3].value)
assert loader_calls == ['mmc-amd_train_balance','mmc-amd_val']
result = dict(state='passed', time=datetime.now().astimezone().isoformat(),
    scope='Saved validation predictions and source audit only; CPU, no training, no GPU inference, no Test access.',
    source_checks=dict(original_screen_files_match_run_SHA=True, mapping_matches_run_SHA=True,
        only_loader_collections=loader_calls, current_split='validation', raw_selection='max validation raw-logit mAP'),
    sample_checks=dict(records=79, support=[20,20,20,19], all22_IDs_labels_exact=True,
        baseline_scores_exact_history=True, train_val_record_IDs_disjoint=True,
        patient_level_independence_not_established=True),
    averaging='Precision/Recall/F1 macro for all displayed historical models; micro/weighted separately recorded, never substituted.',
    score_findings='Historical screen uniformly uses raw logits per class; new softmax reanalysis is a separate convention and cannot overwrite historical selection.',
    leakage_assessment=dict(no_Test_loaded_or_selected_by_this_screen=True,
        historical_seed0_chosen_after_prior_Test_viewing=True,
        exploration_on_reused_validation=True, unbiased_final_Test_claim_not_supported=True),
    baseline=baseline, arms=arms,
    final_claim='Softmax cannot change the argmax confusion matrix or reverse the observed Recall/F1/Accuracy/mS2 decline.')
save(OUT/'audit_results.json', result)
with (OUT/'all_validation_points.csv').open('x', newline='', encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
print(json.dumps({'state':'passed','baseline_softmax':baseline['metrics']['softmax'],
    'selected':{a:{c:arms[a][k]['iteration'] for c,k in [('raw','original_raw_selected'),('softmax','softmax_reanalysis_selected')]} for a in arms}},indent=2))
