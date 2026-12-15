"""Re-lock the unchanged algorithm with audited stable kernel in a new run directory."""
from pathlib import Path
import json,hashlib,copy,datetime
P=Path(__file__).resolve().parent;R=P.parent
OLD=R/'route_decision_protected_control_protocol_20261114';K=R/'route_stable_ratio_kernel_audit_20261114'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8'))
old=js(OLD/'training_protocol.json');kernel=js(K/'execution_receipt.json');ind=js(K/'independent_review_receipt.json')
assert kernel['state']=='PASS_ISOLATED_STABLE_RATIO_KERNEL_AUDIT' and ind['state']=='PASS_INDEPENDENT_SAVED_OUTPUT_CHECK'
for path,h in kernel['source_SHA256'].items():assert sha(Path(path))==h
for path,h in old['source_SHA256'].items():assert sha(Path(path))==h
assert js(OLD/'authorized_training_exit.json')['exit_code']==1
assert not (P/'run').exists()
for source,name in [(OLD/'controlled_fit.py','controlled_fit.py'),(OLD/'single_label_metrics.py','single_label_metrics.py'),(OLD/'launch_authorized_training.py','launch_authorized_training.py'),(K/'route_residual_stable.py','route_residual.py')]:
    with (P/name).open('xb') as q:q.write(source.read_bytes())
assert sha(P/'controlled_fit.py')==js(OLD/'preflight_receipt.json')['runner_SHA256']
c=copy.deepcopy(old);c['fixed_at']=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
c['source_SHA256']={k:v for k,v in old['source_SHA256'].items() if Path(k).name!='route_residual.py'}
for source in [P/'route_residual.py',K/'route_residual_stable.py',K/'execution_receipt.json',K/'independent_review_receipt.json',OLD/'training_protocol.json',OLD/'authorized_training_exit.json',OLD/'run/A_MEAN_CE/failed_last_accepted_DIAGNOSTIC_ONLY.pt']:
    c['source_SHA256'][str(source)]=sha(source)
c['numerical_revision']=dict(kernel='Audited FP64 positive-ratio internal arithmetic, FP32 head and final fusion',kernel_SHA256=sha(P/'route_residual.py'),algorithm_runner_byte_identical_to_old=True,all3_arms_same_kernel=True,fresh_zero_initialization=True,prior_A_updates_not_resumed=6,prior_A_attempts=7,new_budget_max_opportunities_per_arm=200,new_budget_max_total=600,prior_attempt_disclosed_separately=True)
unchanged=['data','model','arms','objective','budget','update','stopping','evaluation','criteria','resource']
assert all(c[k]==old[k] for k in unchanged)
with (P/'training_protocol.json').open('x',encoding='utf-8') as q:json.dump(c,q,ensure_ascii=False,indent=2,allow_nan=False)
with (P/'protocol_revision_audit.json').open('x',encoding='utf-8') as q:json.dump(dict(state='SAME_ALGORITHM_ONLY_NUMERICAL_KERNEL_AND_PROVENANCE_RELOCKED',unchanged_fields=unchanged,old_protocol_SHA256=sha(OLD/'training_protocol.json'),new_protocol_SHA256=sha(P/'training_protocol.json'),old_runner_SHA256=sha(OLD/'controlled_fit.py'),new_runner_SHA256=sha(P/'controlled_fit.py'),new_kernel_SHA256=sha(P/'route_residual.py'),old_training_updates_preserved=6,new_run_initialization='ZERO'),q,ensure_ascii=False,indent=2)
print('STABLE_THREE_ARM_RUN_RELOCKED_FROM_ZERO')
