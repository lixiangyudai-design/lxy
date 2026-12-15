"""One authorized run only; keep server on, never retry, never extend budget."""
from pathlib import Path
import os,sys,json,subprocess,time
H=Path(__file__).resolve().parent
with (H/'launcher_started.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),unix=time.time()),f)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
with (H/'run.log').open('xb') as log:r=subprocess.run([sys.executable,'-B','-u',str(H/'train_controls.py')],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
with (H/'pipeline_exit.json').open('x',encoding='utf-8') as f:json.dump(dict(exit_code=r.returncode,unix=time.time(),no_retry=True),f)
