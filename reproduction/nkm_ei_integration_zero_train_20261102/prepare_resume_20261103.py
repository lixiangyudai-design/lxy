"""Read-only local provenance check; never connects, imports EI or runs a model."""
from pathlib import Path
import ast,hashlib,json,datetime,socket

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'reproduction/nkm_ei_integration_resume_20261103'
OUT.mkdir(exist_ok=True)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
repair=ROOT/'reproduction/nkm_engineering_repair_zero_train_20261102'
manifest=json.loads((repair/'input_manifest.json').read_text(encoding='utf-8'))
checks=[]
for name,expected in manifest.items():
 p=Path(name);actual=digest(p) if p.is_file() else None
 checks.append(dict(path=str(p),expected_sha256=expected,actual_sha256=actual,passed=actual==expected))
assert all(x['passed'] for x in checks),'Protected source changed; do not proceed'
sources=[HERE/'integration_helpers.py',repair/'nkm_pool.py']
for p in sources:ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
upstream=ROOT/'reproduction/ei_ce_drift_component_diagnostic_20261101'
historical=json.loads((upstream/'protocol.json').read_text(encoding='utf-8'))
cp=historical['checkpoints']['BASELINE']
protocol={
 'state':'PREPARED_NOT_EXECUTED_ON_SERVER',
 'scope':'Resume frozen EI integration, initialization equivalence and real TRAIN-batch loss-gradient diagnostics; no optimization',
 'current_adapter_reference':cp,
 'base_checkpoint':historical['base_checkpoint'],
 'base_checkpoint_sha256':historical['base_checkpoint_sha256'],
 'base_state_sha256':historical['base_state_sha256'],
 'configuration_reference':historical['config'],
 'baseline_prediction_local':str(upstream/'baseline_reference.npz'),
 'baseline_prediction_sha256':digest(upstream/'baseline_reference.npz'),
 'nkm':{'dim':768,'blocks':2,'hidden_dim':128,'seed':0,'parameters':395264,'pool_compute':'FP32 with autocast disabled'},
 'required_gates':[
  'Confirm current server root, dependencies, source and checkpoint SHA before GPU use',
  'Confirm GPU is available; never interrupt other jobs',
  'Load original base plus A_MSRA adapter; all original parameters frozen and modules eval',
  'Use current checkpoint features only, not 2026-10-25 historical CLS',
  'Reproduce original single and mean outputs for the same 79 development records exactly',
  'NKM identity pooled CLS and final logits must equal current mean path exactly',
  'Single-instance records must remain exact; original INT/CFP/route logic retained',
  'Only TRAIN records used for loss-gradient probing; no validation backward',
  'Test task losses separately with autograd.grad, no optimizer or parameter update',
  'Respect original EI detach boundaries; fusion CE is not assumed to train NKM',
  'NKM output-layer gradients finite/nonzero for multiview OCT auxiliary CE; hidden-layer zero initialization gradient is expected',
  'Original parameters, buffers, source and checkpoint hashes unchanged; all .grad cleared',
  'Save source, logic and unsupported-claim reviews, then stop without training'],
 'prohibitions':['Test access','optimizer creation','optimizer.step','formal training','hyperparameter search','changing original detach boundaries','server shutdown'],
 'server_connection':'Old 24498 timed out; current SSH endpoint required',
 'local_only_tests':'Protected SHA checks and Python AST syntax; not an EI forward or gradient pass'
}
receipt={'time':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
 'protected_inputs':checks,'prepared_sources':[{'path':str(p),'sha256':digest(p),'AST':'PASS'} for p in sources],
 'server_connected':False,'GPU_forward':'NOT_RUN','loss_gradient_probe':'NOT_RUN','training_updates':0}
for name,data in [('resume_protocol.json',protocol),('local_resume_receipt.json',receipt)]:
 p=OUT/name
 if p.exists():raise FileExistsError(p)
 p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print('Protected inputs:',len(checks),'all match; helper syntax: PASS; server checks: NOT_RUN')
print(OUT)
