from pathlib import Path
import hashlib,json
from datetime import datetime,timezone

O=Path(__file__).resolve().parent;B=O.parent;PREP=B/'route_l2d_candidate_conditioned_preparation_20261115';OLD=B/'route_l2d_fixed_action_screen_20261115'
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
manifest={}
for pinned_list in [PREP/'SHA256SUMS.txt',OLD/'SHA256SUMS.txt']:
    for line in pinned_list.read_text(encoding='utf-8').splitlines():
        sh,p=line.split('  ',1)
        key=str(Path(p).resolve())
        if key in manifest:assert manifest[key]==sh,key
        manifest[key]=sh
keys={
 'matched_protocol':PREP/'matched_protocol.json','prepared_views':PREP/'prepared/current_candidate_views_ZERO_UPDATE.npz',
 'prepared_training':PREP/'prepared/training_views_NOT_TRAINED.npz','prepared_scaling':PREP/'prepared/fixed_scaling_NOT_TRAINED_WEIGHTS.npz',
 'preparation_review':PREP/'final_review_receipt.json','zero_update_review':PREP/'zero_update_receipt.json',
 'old_protocol':OLD/'protocol.json','old_completed':OLD/'run/completed.json',
 'R0_fit':OLD/'run/fit488_predictions.npz','R0_internal':OLD/'run/internal122_predictions.npz'}
old=read(keys['old_protocol']);matched=read(keys['matched_protocol'])
for k in ['fit488','internal122','fit_reference','internal_reference','checker','contract','protection_protocol','protected_IDs']:
    keys[k]=Path(old['sources'][k])
for p in keys.values():
    assert p.exists(),p
    if str(p.resolve()) in manifest:assert h(p)==manifest[str(p.resolve())],p
    elif str(p) in old['source_SHA256']:assert h(p)==old['source_SHA256'][str(p)],p
    else:raise AssertionError(f'No pinned integrity source: {p}')
assert read(keys['preparation_review'])['state']=='PASS_MATCHED_PREPARATION_AND_ZERO_INITIALIZATION'
assert matched['planned_new_fits']==2 and matched['planned_updates_per_new_arm']==200
for name,p in [('selector.py',PREP/'selector_snapshot.py'),('single_label_metrics.py',OLD/'single_label_metrics.py')]:
    assert h(p)==manifest[str(p.resolve())]
    with (O/name).open('xb') as f:f.write(p.read_bytes())
config=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
    authorization='User continued after explicit two-arm matched design and zero-update preparation; run exactlyR1/R2 at200 updates each',
    phase='Fixed two-arm training; previous preparation no_training flags apply to that completed phase, not this authorized execution',
    sources={k:str(v) for k,v in keys.items()},source_SHA256={str(p):h(p) for p in keys.values()},
    arms=['R1','R2'],seed=matched['planned_seed'],optimizer=matched['planned_optimizer'],updates_each=200,max_new_fits=2,
    train_precision='CPU FP32 inputs,parameters,softplus and weighted reduction; prepared FP64 weights cast once toFP32',
    fixed_input='Use precommitted8D probability contrasts and twoCFP weights with shared fit-only scaling',
    training_weights='Prepared per-record duplicate weights and preserved12/26:14/26 target mass; never recomputed during training',
    policy=matched['evaluation_policy'],evaluation='Both terminals fixed before any internal122 endpoint evaluation; no best/checkpoint/threshold search',
    gradient_precheck='At zero, real autograd compared with analytic derivative at recorded FP32 weights; rtol1e-5,atol1e-7. Precheck has zero optimizer updates.',
    stops=['Nonfinite loss,gradients or parameters','Missing new-head gradients','Exactly zero total gradient','Frozen input or pinned source changed','Initialization does not exactly keep anchor'],
    acceptance='Original protection checks on both subsets unchanged; additionally internal>=114 for retaining observed gain. Both stages reported separately, never automatic replacement.',
    no_original_model_forward=True,no_GPU=True,no_DEV79=True,no_Test=True,no_extra_seed=True,no_auto_retry=True,no_auto_followup=True,
    scripts_SHA256={p.name:h(p) for p in [O/'selector.py',O/'single_label_metrics.py',O/'run_fixed_two.py']})
with (O/'execution_protocol.json').open('x',encoding='utf-8') as f:json.dump(config,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(state='FIXED_EXECUTION_PROTOCOL',arms=config['arms'],updates_each=200,total_new_updates=400,seed=0,lr=.001),ensure_ascii=True))
