"""Freeze one norm-matched endpoint control before evaluating its predictions."""
from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent;R=P.parent;S=R/'route_decision_protected_control_stable_run_20261114'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
c=js(S/'training_protocol.json');done=js(S/'run/completed.json');v=js(S/'run/independent_verification.json')
assert done['state']=='COMPLETE_FIXED_THREE_ARM_CONTROL' and v['state']=='PASS_ENDPOINT_SOURCE_METRICS_AND_COUNTS_REPRODUCTION'
for path,h in v['source_SHA256'].items():assert sha(Path(path))==h
paths=[S/'training_protocol.json',S/'run/completed.json',S/'run/independent_verification.json',S/'run/metrics_full.json',Path(c['data']['cache']),Path(c['data']['split']),S/'route_residual.py',S/'single_label_metrics.py']
for name in ['B_COMMON_DIRECTION','C_COMMON_DIRECTION_PROTECTED']:
    checkpoint=S/'run'/name/'terminal.pt';assert sha(checkpoint)==done['terminals'][name]['checkpoint_SHA256'];paths.append(checkpoint)
    paths.extend(S/'run'/name/(subset+'_predictions.npz') for subset in ['fit488','internal122'])
for name in ['route_residual.py','single_label_metrics.py']:
    with (P/name).open('xb') as q:q.write((S/name).read_bytes())
protocol=dict(fixed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),scope='One deterministic B endpoint norm-matching control, no training',source_run=str(S),fit_cache=c['data']['cache'],split=c['data']['split'],formula='theta_match=theta0+kappa*(thetaB-theta0), kappa=norm(thetaC-theta0,2)/norm(thetaB-theta0,2); concatenate only output.weight8 and output.bias1; compute normsFP64 then candidateFP32',baseline='Same zero-last-layer seed0 head; all88 hidden parameters unchanged',kappa_rules='No clipping, no alternate norm, no grid or fitting; if denominator zero or nonfinite stop',candidate='Single functional parameter dictionary, never write into source model or save checkpoint',evaluation=['BASELINE','B_COMMON_DIRECTION','C_COMMON_DIRECTION_PROTECTED','B_L2_MATCHED_TO_C'],metrics='same single_label_metrics softmax probability convention, Macro P/R/F1',core_question='Does one global B shrinkage reproduce C safety and correction at equal parameter L2 displacement?',predefined_interpretation=dict(safety_match='Bmatch corrections>=C and new_errors<=C separately on fit488 and internal122',full_reproduction='Safety match on both splits AND internal mAP,mAUC,mS2,MacroF1 and each class recall >=C',if_reproduced='Current outcomes do not establish a guard-specific benefit beyond this simpler magnitude control',if_not_reproduced='Rules out only this exact parameter-norm control; does not prove uniqueness or generalization'),additional_description='Record delta, route and logit perturbation magnitudes; equal parameter norm does not ensure equal function-space change',tolerances=dict(relative_norm_after_FP32_cast=1e-7,endpoint_logit_reproduction='bitwise'),limits='fit488 upstream in-sample;122 reused development and upstream saw all610. This is post-hypothesis exploratory control, not independent validation.',no=['training','autograd','optimizer','new step or weight search','DEV79','Test','automatic next experiment'],source_SHA256={str(p):sha(p) for p in paths})
with (P/'protocol.json').open('x',encoding='utf-8') as q:json.dump(protocol,q,ensure_ascii=False,indent=2,allow_nan=False)
print('FIXED_ONE_NORM_MATCHED_CONTROL_NO_TRAINING')
