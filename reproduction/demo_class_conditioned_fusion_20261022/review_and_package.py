"""Pre-output implementation review and small source package."""
import ast,hashlib,json,tarfile
from pathlib import Path
from datetime import datetime
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for path in P.glob('*.py'):ast.parse(path.read_text(encoding='utf8'))
cfg=json.loads((P/'config.json').read_text(encoding='utf8'))
cpu=json.loads((P/'cpu_checks_passed.json').read_text(encoding='utf8'));assert cpu['state']=='passed'
paths=['reproduction/demo_bimodal_interface_20261021/bimodal_demo.py',
       'reproduction/demo_residual_bimodal_20261022/residual_demo.py',
       'reproduction/demo_paired_screen_20261022/screen.py',
       'reproduction/demo_group_diagnostic_20261022/interventions.py',
       'reproduction/demo_group_diagnostic_20261022/run_diagnostic_v2.py',
       'reproduction/demo_group_diagnostic_20261022/DeMo门控与特征贡献诊断报告.md',
       'reproduction/demo_metric_audit_20261022/single_label_metrics.py']
review={'state':'passed','time':datetime.now().astimezone().isoformat(),'executor':'current main agent serial; no subagents',
    'source_review':{'actual_call_graph':'BimodalDeMo.forward -> hdm -> atmoe -> expert values[B,3,64]*gates[B,1,3] -> flatten[B,192] CFP,OCT,Joint -> bottleneckBN192 -> biasfreeLinear192to4.',
        'heads':'Current441 checkpoint heads1/dim64 only; multiple-head support not assumed.',
        'new_call_graph':'Frozen cached weighted fused192 -> ClassConditionedGroupGate -> perclass3softmax weights -> each class same-shape B192 -> old frozenBN/classifier -> diagonal logits.',
        'residual_review':'residual_demo.py adds EI logits to alpha*newDeMo; new module neither imports nor calls ResidualDeMo and does not use EI logits for predictions.',
        'historical_source_sha256':{str(x):sha(ROOT/x) for x in paths}},
    'logic_review':{'parameter_count':6572,'gate_input_contains_no_labels':True,'class_weight_sum':3,
        'initial_last_layer_zero':True,'initial_CPU_logits_exact':True,'first_layer_initial_zero_grad_is_expected':True,
        'after_one_smoke_update_all_gate_gradients_nonzero':True,'frozen_BN_eval_override':True,
        'train_cache_only':True,'reuse_positive_allowlist':True,'no_validation_in_gradient':True,
        'same_training_schedule_as_previous_cached_screen':True,'selection_fixed_before_outputs':True},
    'uncertainty_review':{'extra_training_budget_disclosed':True,'reused79val_not_independent':True,
        'gate_calibration_not_new_representation':True,'no_guaranteed_gain':True,
        'stop_if_no_prespecified_candidate':True,'server_kept_on':True},
    'prelaunch_rule':'Only prepare phase allowed until actual79 exact initialization and real gradient/freeze receipts pass; no tolerance relaxation.'}
with (P/'implementation_review.json').open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,indent=2)
files=[x for x in P.iterdir() if x.is_file() and x.suffix in ['.py','.json']]
manifest={x.name:sha(x) for x in files}
with (P/'source_bundle_manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
with tarfile.open(P/'source_bundle.tar.gz','x:gz') as t:
    for f in files+[P/'source_bundle_manifest.json']:t.add(f,arcname=f.name)
print(json.dumps({'state':'reviewed','archive_sha256':sha(P/'source_bundle.tar.gz'),'files':len(files)+1}))
