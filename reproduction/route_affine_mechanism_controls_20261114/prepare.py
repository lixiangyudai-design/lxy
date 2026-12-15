"""Freeze one missing affine CE control and reuse all other historical fits."""
from pathlib import Path
import json,hashlib,datetime,shutil
P=Path(__file__).resolve().parent;R=P.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
old=R/'route_module3_closeout_validation_20261114'
c=read(old/'protocol.json');done=read(old/'completion/completed.json')
inputs={**c['source_SHA256'],**done['source_SHA256']}
for p in [old/'protocol.json',old/'completion/completed.json',old/'completion/AFFINE_CONTROL_SEED0/terminal_raw.pt',old/'completion/AFFINE_CONTROL_SEED0/fit_only_calibration.json',old/'completion/overall_metrics.csv',old/'final_review/independent_review_receipt.json',R/'route_constant_residual_control_20261114/execution_receipt.json']:
    inputs[str(p)]=sha(p)
for sub in ['fit488','internal122']:
    p=old/'completion'/f'{sub}_terminal_predictions.npz';inputs[str(p)]=sha(p)
for name in ['route_residual.py','single_label_metrics.py','interval_helpers.py']:
    source=old/name;inputs[str(source)]=sha(source);shutil.copyfile(source,P/name)
for path,h in inputs.items():assert sha(Path(path))==h,path
protocol=dict(fixed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),purpose='Simplify to affine readout and isolate optimization/calibration contributions, not rescue failed nonlinear stability or select best arm',sources=c['sources'],historical_closeout=str(old),historical_affine_checkpoint=str(old/'completion/AFFINE_CONTROL_SEED0/terminal_raw.pt'),source_SHA256=inputs,
model=dict(input='10 centered branch scores plus original two route weights',actual_input_dimensions=10,hidden='Same frozen seed0 Linear10to8 with bias',activation='Identity',output='Linear8to1 with bias zero-initialized',total_parameters=97,trainable_parameters=9,hidden_parameters=88,function='Affine in inputs; actual unfolded FP32 two-layer implementation retained; no folded deployment claim',no_added_visual_information=True),
new_fits=[dict(name='AFFINE_ORDINARY_CE',hidden_seed=0,direction='Negative gradient of mean fused CE28 normalized to infinity norm1')],max_new_fits=1,max_opportunities=200,ordinary_gradient_tolerance=1e-12,backtracking=dict(start=1.0,shrink=0.5,max_trials=20,armijo=1e-4),
matching='Identical data, initialized tensors, frozen set, target CE28, FP32/FP64 ratio kernel, step and stopping rules, and train-only calibration as saved affine common-direction arm. Only update direction differs. Actual accepted update counts can differ.',
fit_groups=dict(protect_original_correct=449,correctable_CE=28,increase_CFP=27,increase_OCT=1,unreachable_excluded_from_loss=11),
calibration='k=1 if all fit449 remain correct to endpoint; otherwise 0.99 times first analytic loss boundary along k in[0,1]; no internal labels or C targets used. Verify actual FP32 fit449 all remain correct, fail if not.',
arms=['BASELINE','GLOBAL_CONSTANT_REFERENCE','ORDINARY_RAW','ORDINARY_SAFE','COMMON_RAW','COMMON_SAFE'],
reuse='COMMON_RAW/SAFE use the already trained affine100-step terminal exactly; global constant and baseline reuse verified predictions. No LP refit, nonlinear refit, initialization repeats or grid.',
mechanism_contrasts=[dict(question='Safety calibration',pairs=[['ORDINARY_SAFE','ORDINARY_RAW'],['COMMON_SAFE','COMMON_RAW']],interpretation='Report corrections lost/kept, new errors avoided and all metric/recall tradeoffs; do not infer absolute future safety'),dict(question='Common descent direction',pairs=[['COMMON_RAW','ORDINARY_RAW'],['COMMON_SAFE','ORDINARY_SAFE']],interpretation='Matched algorithm comparison. Shared update ceiling and stopping rule, not identical number of steps or guarantee of global optimum'),dict(question='Case dependence',pairs=[['COMMON_SAFE','GLOBAL_CONSTANT_REFERENCE'],['ORDINARY_SAFE','GLOBAL_CONSTANT_REFERENCE']],interpretation='Constant is fixed historical train-only safe control, not optimized to the same CE objective; not a fully capacity/optimizer-matched fit. Do not infer importance only from total count')],
precommitted_analysis=dict(primary='COMMON_SAFE is a mechanism audit reference, already known not to pass all previous above-constant gates; no reset or weakening of old failure',base_candidate='fit corrections>=2/newerrors0; internal corrections>=1/newerrors0; mAP,mAUC,mS2,MacroF1 and every classRecall>=baseline',above_constant='internal correct>=constant,newerrors<=constant,MacroF1>constant,mAP>=constant',dominance='A no worse than B on internal correct,newerrors,mAP,mAUC,mS2,F1 and every classRecall, with at least one strict; mixed tradeoffs reported as MIXED, not overall winner',new_arm_not_promoted='Ordinary CE is a control, not a post-hoc chosen new final model',nonlinear_prior_decision_preserved=True),
evaluation='Only fixed terminal after legitimate early stop or200 opportunities; internal122 evaluated after new fit and calibration finish. Metrics softmax from unified evaluator, Macro P/R/F1, perclass and full sample changes. No79/Test, no upstream forward or GPU.',
limits=['488/122 only a new-head split; frozen upstream saw all610','122 repeatedly used for development; no full-chain OOF or independent generalization','No verified patient mapping','Affine parameterization retains fixed seed0 projection; removing GELU does not prove initialization sensitivity solved','Calibration protects observed original-correct fit records only','No novelty assertion or complete three-module paper ablation'],
safety=dict(no_historical_mutation=True,no_automatic_retry=True,no_budget_extension=True,no_next_experiment=True),scripts_SHA256={p.name:sha(p) for p in sorted(P.glob('*.py'))})
save(P/'protocol.json',protocol)
save(P/'serial_prelaunch_review.json',dict(source_review='Pinned historical sources and affine checkpoint; exact layout cache index0 only',logic_review='Only missing affine ordinary CE fit; two-by-two direction/calibration comparisons; no nonlinear rescue or best-arm choice',unproven_review='No independent generalization, initialization-stability or novelty conclusion',new_fit_budget=1,new_opportunities_max=200,precommitted_before_new_fit=True))
print(json.dumps(dict(state='PROTOCOL_FIXED',new_fits=1,max_opportunities=200,source_count=len(inputs)),ensure_ascii=False))
