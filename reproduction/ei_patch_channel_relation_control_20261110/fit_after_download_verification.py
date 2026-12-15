"""Continue unchanged fit only after resolving a pre-optimizer missing-file failure."""
from pathlib import Path
import json,hashlib,importlib.util,traceback
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((H/'recovery_launch_pins.json').read_text())
for n,w in pins.items():assert sha(H/n)==w,n
recovery=json.loads((H/'download_verification_recovery.json').read_text())
assert recovery['state']=='PASS' and recovery['prior_optimizer_updates']==0
assert not (H/'started_fit.json').exists() and not (H/'completed_fit.json').exists()
assert 'FileNotFoundError' in json.loads((H/'failed_fit.json').read_text())['traceback']
with (H/'fit_continuation_started.json').open('x') as f:json.dump({'unchanged_training_source':sha(H/'fit_fixed_controls.py'),'prior_training_updates':0,'fixed_steps_each':50,'total':250},f)
spec=importlib.util.spec_from_file_location('fixed_fit',H/'fit_fixed_controls.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
try:module.main()
except Exception as e:
    with (H/'failed_fit_continuation.json').open('x') as f:json.dump({'error':str(e),'traceback':traceback.format_exc(),'next':'STOP_NO_RETRY'},f,indent=2)
    raise
