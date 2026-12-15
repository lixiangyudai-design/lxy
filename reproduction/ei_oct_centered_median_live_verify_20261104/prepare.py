from pathlib import Path
import ast,hashlib,json
H=Path(__file__).resolve().parent;R=H.parent;PRE=R/'lmf_integration_zero_train_20261104';OFF=R/'ei_oct_centered_median_offline_20261104'
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
for src,n in [(PRE/'integration_helpers.py','integration_helpers.py'),(OFF/'median_offline_outputs.npz','offline_reference.npz')]:
 with (H/n).open('xb') as f:f.write(src.read_bytes())
manifest=json.loads((PRE/'input_manifest.json').read_text(encoding='utf-8-sig'))
for n in ['current_val_CLS.npz','initialization_outputs.npz']:
 manifest[REMOTE+'nkm_ei_integration_resume_20261103/'+n]=sha(R/'nkm_ei_integration_resume_20261103/verified_download'/n)
save('input_manifest.json',manifest)
save('protocol.json',dict(scope='Frozen true EI forward integration verification only; no training',seed=0,records=79,class_order=['no_amd','dry_amd','pcv','wet_amd'],
 resume_reference=REMOTE+'nkm_ei_integration_resume_20261103/resume_protocol.json',configuration_reference=REMOTE+'msra_supcon_paired_screen_20261101/CE_ONLY/fusion_loss_control.json',
 component_reference=REMOTE+'ei_ce_drift_component_diagnostic_20261101/BASELINE_components.npz',per_OCT_reference=REMOTE+'nkm_ei_integration_resume_20261103/current_val_CLS.npz',
 offline_reference_sha256=sha(H/'offline_reference.npz'),model_state_sha256='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc',
 numeric_contract='Original backbone/heads BF16-SDPA; median FP64 reductions and FP32 output, original final fusion FP32. Not native all-BF16 aggregation.',
 integration='Temporary norm hook for original mean CLS and OCT fc output hook for parameter-free evidence correction. Original model source/weights untouched. Same first-stage sorted-first OCT.',
 required=['All134 actual per-view CLS and native OCT head scores match audited caches exactly','All79 original single/mean logits equal references exactly','All79 live median logits/OCT scores/route/CFP equal offline arrays exactly','All66 K1/K2 unchanged','INT/CFP/meanCLS/route and first-stage outputs unchanged between mean and median','Original model state hash unchanged; all.eval, all gradsNone; no optimizer'],
 invalid_action='Stop on any failed condition; no tolerance relaxation, retries, source fixes during execution, Test or extra experiments',
 no_training=True,no_backward=True,no_optimizer=True,no_Test=True,no_parameter_search=True,no_dependency_install=True,no_weight_download=True,keep_server_on=True))
save('pre_execution_review.json',dict(serial_root_only=True,source_review='Pinned original source/base/MSRA hashes and current same-state references; no historical source or prediction overwrite.',
 logic_review='Live per-view scores collected through original OCT head with original fixed first-stage context. Original mean pass recomputes router naturally. Correction hook changes OCT score only and promotes its output toFP32 to match offline arithmetic; no feature/route edits.',
 unsupported_information_review='This verifies deployment arithmetic on reused development records, not independent validation or novelty. A pass does not authorize training or prove performance on new data.'))
for f in H.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
print(json.dumps(dict(state='PREPARED',offline_sha256=sha(H/'offline_reference.npz'))))
