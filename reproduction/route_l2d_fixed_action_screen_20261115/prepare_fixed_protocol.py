from pathlib import Path
import hashlib,json,shutil
from datetime import datetime,timezone

O=Path(__file__).resolve().parent
B=O.parent
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
src={
 'prepared':B/'route_score_cls_matched_preparation_20261115/prepared/fixed_input_views_TRAIN_SOURCE_ONLY.npz',
 'fit488':B/'route_score_cls_matched_screen_20261115/run/fit488_predictions.npz',
 'internal122':B/'route_score_cls_matched_screen_20261115/run/internal122_predictions.npz',
 'prior_protocol':B/'route_score_cls_matched_screen_20261115/protocol.json',
 'prior_completed':B/'route_score_cls_matched_screen_20261115/run/completed.json',
 'prior_action_audit':B/'route_l2d_action_loss_data_audit_20261115/source_manifest.csv',
 'ranking_protocol':B/'tmf_relative_ranking_control_20261106/protocol.json',
 'metric':B/'route_module3_closeout_validation_20261114/single_label_metrics.py',
 'checker':B/'route_preserved_gain_boundary_audit_20261115/check_candidate.py',
 'contract':B/'route_preserved_gain_boundary_audit_20261115/protected_reference_contract.json',
 'protection_protocol':B/'route_preserved_gain_boundary_audit_20261115/protocol.json',
 'protected_IDs':B/'route_preserved_gain_boundary_audit_20261115/results/protected_correct_records.csv',
 'fit_reference':B/'route_module3_closeout_validation_20261114/completion/fit488_terminal_predictions.npz',
 'internal_reference':B/'route_module3_closeout_validation_20261114/completion/internal122_terminal_predictions.npz',
}
old=json.loads(src['ranking_protocol'].read_text(encoding='utf-8-sig'))
assert old['seed']==0 and old['optimizer']=={'name':'Adam','lr':0.001,'weight_decay':0.0} and old['updates']==200
with (O/'single_label_metrics.py').open('xb') as f:f.write(src['metric'].read_bytes())
protocol={
 'fixed_at_utc':datetime.now(timezone.utc).isoformat(),
 'authorization':'User continued after explicit recommendation to learn keep/adopt of two fixed predictions; one bounded training-internal engineering screen',
 'name':'L2D-inspired action responsibility screen; NOT author K+J loss reproduction, NOT a new-loss claim',
 'sources':{k:str(v) for k,v in src.items()},
 'source_SHA256':{str(v):h(v) for v in src.values()},
 'class_order':['no_amd','dry_amd','pcv','wet_amd'],
 'actions':{'0':'PROTECTED_ANCHOR_logits','1':'SCORES_PLUS_CLS_RAW_logits'},
 'input':'Unchanged already frozen/preprocessed SCORES_PLUS_CLS 8D view; no new input fit, no dimensionality search',
 'head':'Linear8to1, bias,9 trainable scalars; all zero',
 'deployment_rule':'score>0 adopts full candidate logits; score<=0 keeps full anchor logits. Threshold0 fixed; no mixtures',
 'fit':'same488 source records, loss mask exactly-one-correct26:12adopt,14keep; no tie winner invented',
 'target':'gain=b1-b0 in{-1,+1}',
 'loss':'mean softplus(-gain*decision_score) over26; same pairwise logistic functional form tried previously, new fixed-action prediction objects',
 'seed':0,'optimizer':old['optimizer'],'updates':200,'batch':'all26 action preferences every update',
 'precision':'CPU float32; deterministic,4threads',
 'evaluation':'Zero initialization equivalence; terminal200 only, no best/intermediate internal selection',
 'comparators':['BASELINE_TWO_MODULE_REFERENCE','PROTECTED_ANCHOR','FIXED_RAW_PROPOSAL','FIXED_SAFE_PROPOSAL','ACTION_SELECTOR'],
 'protection':'Locked contract unchanged; all fit/internal protectedIDs and overall/class floors; internal>=112 for additional classification benefit; never automatic replacement',
 'fitting_does_not_use_internal_labels':True,
 'stops':['Nonfinite loss,gradient or parameters','Missing new-head gradient','Unexpected exactly zero total gradient','Changed frozen inputs/source hashes'],
 'limits':['Upstream saw all610, not full-chain OOF','Candidate itself fitted on fitting subset; postfit targets may be optimistic',
           'Internal122 repeatedly reused, not independent','No dry/no_amd unique action labels',
           'Different responsibility/output object from route regression, not isolated proof of loss superiority',
           'Hard action changes full probability vector and may harm ranking even for unchanged class'],
 'no_autoretry':True,'no_extra_seed':True,'no_budget_extension':True,'no_new_threshold':True,
 'no_original_model_forward':True,'no_GPU':True,'no_DEV79':True,'no_Test':True,'no_auto_followup':True,
 'scripts_SHA256':{p.name:h(p) for p in [O/'selector.py',O/'train_fixed.py',O/'single_label_metrics.py']},
}
with (O/'protocol.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
print(json.dumps({'state':'FIXED_ONE_ACTION_SELECTOR_SCREEN','parameters':9,'updates':200,'lr':0.001,'seed':0,'data':'26TRAIN-only preferences;122terminal only'},ensure_ascii=True))
