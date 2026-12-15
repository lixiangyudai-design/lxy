from pathlib import Path
import ast,hashlib,json
H=Path(__file__).resolve().parent;R=H.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
original=R/'lmf_bimodal_interface_precheck_20261101'
for name in ['bimodal_lmf.py']:
 data=(original/name).read_bytes()
 with (H/name).open('xb') as f:f.write(data)
helper=R/'nkm_ei_integration_zero_train_20261102/integration_helpers.py'
with (H/'integration_helpers.py').open('xb') as f:f.write(helper.read_bytes())
manifest=json.loads((R/'nkm_single_screen_20261103/input_manifest.json').read_text(encoding='utf-8-sig'))
prefix='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'
for name,h in json.loads((original/'input_manifest.json').read_text(encoding='utf-8-sig')).items():
 if name.endswith('BASELINE_components.npz'):manifest[prefix+'ei_ce_drift_component_diagnostic_20261101/BASELINE_components.npz']=h
save('input_manifest.json',manifest)
save('protocol.json',dict(scope='LMF and matched MLP zero-update GPU interface verification; frozen paired TRAIN cache preparation',
 class_order=['no_amd','dry_amd','pcv','wet_amd'],seed=0,LMF_rank_probe_only=4,LMF_parameters=24616,MLP_hidden_probe_only=16,MLP_parameters=24660,
 model_state='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc',
 configuration_reference=prefix+'msra_supcon_paired_screen_20261101/CE_ONLY/fusion_loss_control.json',
 resume_reference=prefix+'nkm_ei_integration_resume_20261103/resume_protocol.json',
 train_OCT_reference=prefix+'nkm_single_screen_20261103/current_train_CLS.npz',
 val_OCT_reference=prefix+'nkm_ei_integration_resume_20261103/current_val_CLS.npz',
 validation_reference=prefix+'nkm_ei_integration_resume_20261103/initialization_outputs.npz',
 components_reference=prefix+'ei_ce_drift_component_diagnostic_20261101/BASELINE_components.npz',
 operations=['source/checkpoint/hash verification','reuse previously extracted OCT; one frozen standard forward per TRAIN batch for CFP','check all610 first-OCT features exactly against reused cache','reproduce79 baseline single and mean logits','GPU FP32 and BF16-autocast head shape/finite TRAIN-only CE gradients','hash original and new head states unchanged; stop'],
 train_preprocessing='Official deterministic eval preprocessing; same batch8 and record order as cache; balanced rows retained as index mapping only',
 feature_provenance='TASK-FITTED TRAIN features, not OOF; val reused development only; not patient-independent',
 optimizer_instances=0,parameter_updates=0,new_head_validation_metrics=False,no_Test=True,no_dependency_install=True,no_automatic_training=True))
save('pre_execution_review.json',dict(source_review='Pinned current EI config/base/MSRA SHA and OCT extraction receipts; all610 IDs/labels/first-OCT checked live; val exact single/mean reproduction required',
 logic_review='CFP extracted with fixed first-stage sorted-first OCT. Reuse OCT bags with unchanged INT/MSRA/heads. New heads receive postnorm CFP and GPU OCT mean directly; no old fusion detach in new head loss.',
 unsupported_claim_review='No accuracy efficacy, no baseline-equivalent new random head, no OOF or patient independence claim. BF16 finite compatibility does not imply FP32/BF16 equality. No training authorized by this probe.',
 serialized_by='root only; no agents'))
for p in H.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
print(json.dumps(dict(state='PREPARED',directory=str(H),syntax='PASS',modules={n:sha(H/n) for n in ['bimodal_lmf.py','integration_helpers.py']})))
