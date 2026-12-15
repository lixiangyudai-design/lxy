"""Prepare a strict frozen EI replay test; no training or local model execution."""
from pathlib import Path
import ast,hashlib,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;R=ROOT/'reproduction';OLD=R/'cmsa_zero_train_interface_audit_20261105';LIVE=R/'ei_oct_centered_median_live_verify_20261104';SERVER='/root/autodl-tmp/ei_reproduction_20261017/code'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
q=json.loads((OLD/'probe_result.json').read_text(encoding='utf-8'));assert q['adapter_prototype']['actual_params']==236097 and q['adapter_prototype']['identity']['max_abs_error']==0
source=OLD/'probe.py';tree=ast.parse(source.read_text(encoding='utf-8'));node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='IsolatedBottleneckCMSA');cls=ast.get_source_segment(source.read_text(encoding='utf-8'),node)
header='''from pathlib import Path
import hashlib,importlib.util,sys
sys.dont_write_bytecode=True
import torch
from torch import nn
from torch.nn import functional as F
P=Path(__file__).resolve().parent/'author_attention_modules.py'
assert hashlib.sha256(P.read_bytes()).hexdigest()=='8b999b2fabf9522165f206ee690c6e6940fb00c20652069ae6d622a8ba24b7fe'
spec=importlib.util.spec_from_file_location('audited_CMSA_author_runtime',P);am=importlib.util.module_from_spec(spec);spec.loader.exec_module(am)
'''
payload=header+cls+'\n';ast.parse(payload)
with (H/'adapter_runtime.py').open('x',encoding='utf-8') as f:f.write(payload)
for p,n in [(R/'ei_remaining_errors_module_search_20261105/author_sources/FGDL__models__attention_modules.py','author_attention_modules.py'),(LIVE/'median_readout.py','median_readout.py')]:
 with (H/n).open('xb') as f:f.write(p.read_bytes())
inputs=json.loads((LIVE/'input_manifest.json').read_text(encoding='utf-8'))
# Exact authoritative same-state metadata and small validation caches only.
for path in [SERVER+'/reproduction/ei_ce_drift_component_diagnostic_20261101/BASELINE_components.npz',SERVER+'/reproduction/nkm_ei_integration_resume_20261103/current_val_CLS.npz']:
 assert path in inputs
remote_new=SERVER+'/reproduction/cmsa_frozen_ei_equivalence_20261105'
protocol=dict(created=datetime.datetime.now().astimezone().isoformat(),scope='Frozen same-state all79 validation equivalence only; no efficacy experiment or new metrics',
 original_model_state='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc',seed=0,new_params=236097,
 configuration_reference=SERVER+'/reproduction/msra_supcon_paired_screen_20261101/CE_ONLY/fusion_loss_control.json',resume_reference=SERVER+'/reproduction/nkm_ei_integration_resume_20261103/resume_protocol.json',
 components=SERVER+'/reproduction/ei_ce_drift_component_diagnostic_20261101/BASELINE_components.npz',features=SERVER+'/reproduction/nkm_ei_integration_resume_20261103/current_val_CLS.npz',
 prior_live_outputs=SERVER+'/reproduction/ei_oct_centered_median_live_verify_20261104/verified_download/live_outputs.npz',
 fallback_prior_live_outputs=SERVER+'/reproduction/ei_oct_centered_median_live_verify_20261104/live_outputs.npz',
 capture='Both original branches final block pre-hook AFTER existing MSRA; no original-source edits. Temporarily disable capture during replay.',
 replay='Same existing final block -> same norm -> original I1 mean -> original fc; preserve original feature layout and BF16 autocast',
 operator='One fixed64-channel source-identical isolated prototype, FP32 core/zero up, no optimizer; all original and new modules eval/frozen',
 multi_OCT='Original stage1 sorted-first anchor. Use candidate0 CFP pre-final tokens in every pair. Retain only candidate0 CFP output; all OCT views retained. Original mean CLS router + fixed median readout.',
 comparisons=['Original per-view CLS/heads versus bypass final-block replay','Bypass versus zero-up CMSA final-block replay','Original single, mean and centered-median final logits versus replay counterpart'],
 strict='All comparisons torch.equal/np.array_equal, max difference0. Any mismatch stops; no tolerance relaxation, checkpoint changes, corrected output substitutions or automatic reruns.',
 actual_execution_requires=['SSH restored with pinned host key','Source/checkpoint SHA all match','GPU is idle enough; do not interrupt any job','No server shutdown or restart'],
 no_training=True,no_backward=True,no_optimizer=True,no_Test=True,no_parameter_search=True,no_checkpoint_write=True,no_original_source_write=True,no_classification_metric_calculation=True,
 stop='Save strict pass or exact failed stage; no training/extra inference beyond planned equivalence',server_kept_on=True)
save('protocol.json',protocol);save('expected_inputs.json',inputs)
save('preparation_receipt.json',dict(state='PREPARED_NOT_EXECUTED',local_CPU_interface_verified=True,remote_execution='NOT_RUN:33346 refused TCP connection this turn',author_source_sha256=sha(H/'author_attention_modules.py'),adapter_source_sha256=sha(H/'adapter_runtime.py'),class_definition_sha256=hashlib.sha256(cls.encode()).hexdigest(),copied_from=str(source),original_CPU_probe_sha256=sha(source),prepared_files={p.name:sha(p) for p in H.iterdir() if p.is_file()},no_training=True,no_Test=True))
print(json.dumps({'state':'PREPARED_NOT_EXECUTED','new_params':236097,'remote_directory':remote_new}))
