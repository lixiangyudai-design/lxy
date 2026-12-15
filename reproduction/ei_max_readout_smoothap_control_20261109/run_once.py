"""Ordinary one-shot launcher. Historical determinism env preserved."""
from pathlib import Path
import subprocess,json,sys,time,os
H=Path(__file__).resolve().parent
assert not (H/'started.json').exists() and not (H/'pipeline_exit.json').exists()
env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
with (H/'run.log').open('x',encoding='utf-8') as f:p=subprocess.run([sys.executable,str(H/'train_ap_once.py')],cwd=H,stdout=f,stderr=subprocess.STDOUT,env=env)
with (H/'pipeline_exit.json').open('x',encoding='utf-8') as f:json.dump(dict(exit_code=p.returncode,unix=time.time()),f)
