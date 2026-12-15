"""Ordinary single-job launcher, not an agent. Never retry/resume."""
from pathlib import Path
import json,os,subprocess,sys,time
H=Path(__file__).resolve().parent
assert not (H/'launcher_started.json').exists(),'Existing task; never rerun'
env=dict(os.environ,EI_USE_SDPA='1',PYTHONDONTWRITEBYTECODE='1')
log=(H/'run.log').open('x',encoding='utf-8')
process=subprocess.Popen([sys.executable,'-B',str(H/'run_single.py')],stdout=log,stderr=subprocess.STDOUT,
                         cwd=H.parents[1],env=env,start_new_session=True)
with (H/'launcher_started.json').open('x',encoding='utf-8') as f:
    json.dump(dict(pid=process.pid,unix=time.time(),command='run_single.py',one_run_only=True),f,indent=2)
print(json.dumps(dict(pid=process.pid,log=str(H/'run.log'))),flush=True)
