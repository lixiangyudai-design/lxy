"""Ordinary process launcher, not an agent or a job scheduler."""
from pathlib import Path
import json,os,subprocess,sys,time
H=Path(__file__).resolve().parent;root=H.parent.parent
env=dict(os.environ,EI_USE_SDPA='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
with (H/'run.log').open('x') as log:
 p=subprocess.Popen([sys.executable,str(H/'screen.py')],cwd=str(root),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
 with (H/'launch.json').open('x') as f:json.dump(dict(actual_python_pid=p.pid,launcher_pid=os.getpid(),start=time.time()),f)
 rc=p.wait()
with (H/'pipeline_exit.json').open('x') as f:json.dump(dict(actual_python_pid=p.pid,exit_code=rc,finished_unix=time.time()),f)
sys.exit(rc)
