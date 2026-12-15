"""Ordinary finite inference launcher, not an agent or training task."""
from pathlib import Path
import json,os,subprocess,sys,time
TASK=Path(__file__).resolve().parent
HERE=TASK/'layout_consistent_run'
HERE.mkdir(exist_ok=False)
with (HERE/'run.log').open('x') as log:
    env=dict(os.environ,EI_USE_SDPA='1')
    child=subprocess.Popen([sys.executable,'-u',str(TASK/'frozen_mean_probe_v3.py')],cwd=str(TASK.parents[1]),env=env,stdout=log,stderr=subprocess.STDOUT)
    with (HERE/'launch.json').open('x') as f:json.dump(dict(pid=child.pid,time_unix=time.time(),kind='finite_frozen_inference_only'),f)
    code=child.wait()
with (HERE/'exit.json').open('x') as f:json.dump(dict(exit_code=code,time_unix=time.time()),f)
sys.exit(code)
