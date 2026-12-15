"""Ordinary one-shot launcher, not an agent; never stops server."""
from pathlib import Path
import subprocess,json,sys,time,os
H=Path(__file__).resolve().parent
assert not (H/'started.json').exists() and not (H/'pipeline_exit.json').exists()
with (H/'run.log').open('x',encoding='utf-8') as f:
 p=subprocess.run([sys.executable,str(H/'train_once.py')],cwd=H,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1'))
with (H/'pipeline_exit.json').open('x',encoding='utf-8') as f:json.dump(dict(exit_code=p.returncode,unix=time.time()),f)
