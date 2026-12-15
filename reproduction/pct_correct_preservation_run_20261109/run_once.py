from pathlib import Path
import os,sys,subprocess,time,json
H=Path(__file__).resolve().parent
with (H/'launcher_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),unix=time.time()),f)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
with (H/'run.log').open('xb') as f:
    rc=subprocess.run([sys.executable,str(H/'train_pct_once.py')],env=env,cwd=H.parent.parent,stdout=f,stderr=subprocess.STDOUT).returncode
with (H/'pipeline_exit.json').open('x') as f:json.dump(dict(exit_code=rc,unix=time.time()),f)
sys.exit(rc)
