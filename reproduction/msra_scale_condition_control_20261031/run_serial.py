"""Finite serial subprocess launcher, not an agent; no retries/shutdown actions."""
from pathlib import Path
import json,os,subprocess,sys,time
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
mode=sys.argv[1];assert mode in ['preflight','train']
phases=['preflight'] if mode=='preflight' else ['A_MSRA','B_SELF','C_INT']
if mode=='train':
    assert json.loads((OUT/'preflight/passed.json').read_text())['state']=='passed'
    assert json.loads((OUT/'formal_launch_review.json').read_text())['state']=='PASS'
assert all(not (OUT/name).exists() for name in phases)
for name in phases:
    with (OUT/(name+'.log')).open('x') as log:
        child=subprocess.Popen([sys.executable,'-u',str(OUT/'run_trial.py'),name],cwd=ROOT,
             env=dict(os.environ,EI_USE_SDPA='1',ACCELERATE_MIXED_PRECISION='bf16'),
             stdout=log,stderr=subprocess.STDOUT)
        with (OUT/('launch_'+name+'.json')).open('x') as f:json.dump(dict(pid=child.pid,time_unix=time.time(),phase=name),f)
        code=child.wait()
    with (OUT/(name+'_exit.json')).open('x') as f:json.dump(dict(exit_code=code,time_unix=time.time()),f)
    if code!=0:raise SystemExit(code)
with (OUT/(mode+'_serial_completed.json')).open('x') as f:json.dump(dict(state='completed',phases=phases,time_unix=time.time()),f)
