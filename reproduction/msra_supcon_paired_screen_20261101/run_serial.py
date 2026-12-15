"""Finite serial ordinary subprocess launcher; not an agent; no auto retries."""
from pathlib import Path
import json,os,subprocess,sys,time
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
assert json.loads((OUT/'formal_launch_review.json').read_text())['state']=='PASS'
phases=['CE_ONLY','CE_SUPCON']
assert all(not (OUT/arm).exists() for arm in phases)
for arm in phases:
    with (OUT/(arm+'.log')).open('x') as log:
        child=subprocess.Popen([sys.executable,'-u',str(OUT/'run_trial.py'),arm],cwd=ROOT,
            env=dict(os.environ,EI_USE_SDPA='1',ACCELERATE_MIXED_PRECISION='bf16',OPENBLAS_NUM_THREADS='4'),
            stdout=log,stderr=subprocess.STDOUT)
        with (OUT/('launch_'+arm+'.json')).open('x') as f:json.dump(dict(pid=child.pid,time_unix=time.time(),arm=arm),f)
        code=child.wait()
    with (OUT/(arm+'_exit.json')).open('x') as f:json.dump(dict(exit_code=code,time_unix=time.time()),f)
    if code:raise SystemExit(code)
with (OUT/'train_serial_completed.json').open('x') as f:json.dump(dict(state='completed',arms=phases,total_updates=294,time_unix=time.time()),f)
