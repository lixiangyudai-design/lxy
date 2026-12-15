from pathlib import Path,PurePosixPath
import json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SRC=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,x):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
source=read(SRC/'protocol_locked.json');split=read(SRC/'split_locked.json')
checkpoint=read(SRC/'verified_download/stages/MSRA/completed.json')
assert source['unique_fit']==488 and source['upstream_excluded']==122
inputs={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [SRC/'protocol_locked.json',SRC/'split_locked.json',
    SRC/'collections/fit_balance/anno.txt',SRC/'collections/fit_unique/anno.txt',SRC/'verified_download/stages/MSRA/completed.json',
    SRC/'verified_download/export_completed.json',SRC/'verified_download/heldout122_outputs.npz',
    ROOT/'nets/ei_fusion.py',ROOT/'nets/processor.py']}
# Runtime source paths use only POSIX strings, never Windows Path serialization.
remote_src=PurePosixPath('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction')/SRC.name
protocol=dict(state='LOCKED_BEFORE_EXTRACTION_OR_ROUTE_UPDATES',arms={'A_ORIGINAL_PRIOR':[1,.001],'B_UNSCALED_CE':[1,1]},
    source_run=SRC.name,source_remote=str(remote_src),source_checkpoint=str(remote_src/'checkpoints/MSRA/runs_0/best_model.pkl'),
    source_checkpoint_SHA256=checkpoint['checkpoint_SHA256'],source_model_state=checkpoint['final_state_SHA256'],
    source_heldout_SHA256=inputs[str((SRC/'verified_download/heldout122_outputs.npz').relative_to(ROOT)).replace('\\','/')],
    source_code_SHA256=source['code_SHA256'],source_provenance_local_SHA256=inputs,
    records=dict(train_unique=488,train_balanced_rows=936,each_class_balanced_rows=234,heldout=122),
    seed=0,batch_size=8,updates_each=200,arms_run_once=True,evaluation_steps=[0,200],selection='Fixed200 endpoint only',
    architecture='Original nn.Linear(1536,2)+softmax;3074 trainable parameters; no new network',
    initialization='Both arms exact same learned original router at frozen new488 EI+MSRA endpoint',
    train_input='Frozen deterministic sorted-first stage1, all-OCT stage2 postnorm mean; identical cached features both arms',
    input_protocol_limit='Cache adaptation differs from original online augmented random-single training; not a replay of original EI training',
    fusion_loss='Original full second-module readout: CE(w_F*s_F+w_O*corrected_OCT,y),weight1',
    route_target='argmin of raw uncorrected mean branch CE times arm-specific prior, detached',
    route_loss='Original nll(log(w+1e-8),target),weight0.1',
    auxiliary_losses='Original first-stage CE sum weight0.3 + second-stage uncorrected mean CE sum weight1; constants because all branches frozen',
    primary_readout='median',secondary_readout='mean',
    only_difference='Prior multipliers used to construct route supervision target',
    optimizer=dict(name='SGD',lr=.001,momentum=.95,weight_decay=.0001,reset_state=True),
    scheduler=dict(name='Original CosineWithWarmup',inter_val=118,warmup_steps=118,total_steps=5900,eta_min=1e-7),
    optimizer_state_limit='Old upstream optimizer state not saved; same fresh SGD/momentum buffers and LR reset in both arms, not exact trajectory continuation',
    batch_order='Seed0 NumPy default_rng, shuffle existing936 balance-row positions each epoch; same200 index batches both arms',
    precision='Original CUDA BF16 Linear and FP32 Softmax/loss behavior; strict bitwise step0 check against saved122 required',
    freeze=['DINO/MoR in both stages','INT','MSRA','all modality classifiers','all original buffers','mean and centered-median readout rules'],
    evaluation='All7 overall metrics, per-class metrics,confusion,corrections and new errors; no intermediate heldout evaluation',
    evidence_groups='Prior9 CFP-only correct,8 OCT-only correct,13 both wrong; all122 retained, no subset-based fitting',
    interpretation_gate='B must exceed A and frozen baseline correct count and MacroF1; mAP not lower than either; each class recall not below frozen baseline. Failure:report trades, no complete-solution claim.',
    no_claim='This is an exploratory matched route-supervision mechanism test, not third-module novelty or independent patient-level validation',
    stop=['source or ID mismatch','step0 any route/fusion logit inequality','nonfinite loss/gradient/parameter','frozen input or original checkpoint mutation','after200 each:stop regardless of results'],
    no_other_modules=True,no_Test=True,no_development79=True,no_extra_seeds_or_search=True)
save('protocol_locked.json',protocol)
save('source_bindings.json',dict(source_remote=str(remote_src),source_protocol_SHA256=sha(SRC/'protocol_locked.json'),
    expected_checkpoint_SHA256=checkpoint['checkpoint_SHA256'],train_ids=split['fit_ids'],holdout_ids=split['holdout_ids']))
print(json.dumps(dict(state='PROTOCOL_LOCKED',updates_each=200,trainable_parameters=3074,primary='median',secondary='mean')))
