"""Freeze the six user-provided weights before computing any fusion results."""
from pathlib import Path
from datetime import datetime
import json,hashlib,difflib
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
source=ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'
raw=source.read_text(encoding='utf8')
adapted=raw.replace('"""Explicit four-class probability evaluation; preserve raw-score compatibility."""',
    '"""Probability-input adapter of the audited metrics. No Softmax or renormalization."""')
adapted=adapted.replace('def evaluate(logits, labels):','def evaluate_probabilities(probabilities, labels):').replace('np.asarray(logits, dtype=np.float64)','np.asarray(probabilities, dtype=np.float64)')
old='''    shifted = z - z.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    prob /= prob.sum(axis=1, keepdims=True)
    pred = z.argmax(axis=1)
    assert np.array_equal(pred, prob.argmax(axis=1))'''
new='''    assert (z >= 0).all() and (z <= 1).all()
    prob = z
    pred = prob.argmax(axis=1)'''
assert old in adapted
adapted=adapted.replace(old,new)
adapted=adapted.replace("for convention, scores in [('raw', z), ('softmax', prob)]:", "for convention, scores in [('softmax', prob)]:")
adapted=adapted.replace('argmax_unchanged_by_softmax=True, class_order=list(CLASS_NAMES))',
    'probabilities_reused_without_softmax=True, class_order=list(CLASS_NAMES))')
assert 'np.exp(' not in adapted and "('raw'," not in adapted
with (P/'single_label_probability_metrics.py').open('x',encoding='utf8') as f:f.write(adapted)
with (P/'metric_adapter_diff.txt').open('x',encoding='utf8') as f:
    f.write(''.join(difflib.unified_diff(raw.splitlines(True),adapted.splitlines(True),fromfile=str(source),tofile='single_label_probability_metrics.py')))
protocol=dict(time_frozen=datetime.now().astimezone().isoformat(),lambda_values=[0,0.10,0.25,0.50,0.75,1.00],
    formula='p_final=(1-lambda)*softmax(EI_logits)+lambda*softmax(D2_logits)',
    eligibility='Only 0.10,0.25,0.50,0.75 can be candidates; endpoints are controls',
    input_storage_verified='float32 logits, shape [79,4]; CPU float64 Softmax exactly once per branch',
    class_order=['no_amd','dry_amd','pcv','wet_amd'],sample_count=79,
    acceptance=dict(min_correct=67,min_mS2=0.892649,min_Macro_F1=0.846982,
                    min_no_amd_recall=1.0,min_dry_recall=0.80,min_PCV_recall=0.85,min_wet_recall=0.736842),
    acceptance_scope='User-provided decimal development thresholds; unrounded metrics tested with at most 1e-12 float comparison tolerance',
    ranking_scores='Already fused probabilities directly; no second Softmax, clipping, log conversion or probability renormalization',
    metrics_source=str(source),metrics_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    adapter_scope='Preserve audited metric formulas and sklearn calls; probability input boundary only; raw-logit ranking path removed',
    endpoint_gate='All complete metrics must reproduce existing EI and D2 audited values before evaluating intermediate weights',
    search_policy='One batch with precisely six values; no added values, fine grid, fitted weights, modules, training or Test',
    reporting='Report all six and all passing intermediate values; do not designate a unique post-hoc best model',
    stop='Finish outputs, then stop; no next experiment')
with (P/'fixed_protocol.json').open('x',encoding='utf8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
print(json.dumps({'protocol_frozen':True,'lambda_values':protocol['lambda_values'],'no_fusion_results_computed':True}))
