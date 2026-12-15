from pathlib import Path
import os,sys,subprocess,json,time
h=Path(__file__).resolve().parent
assert not (h/'pipeline_started.json').exists()
(h/'pipeline_started.json').write_text(json.dumps(dict(pid=os.getpid(),unix=time.time())),encoding='utf8')
env=os.environ.copy();env.update(EI_USE_SDPA='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
with (h/'run.log').open('xb') as f:
 for name in ['export_without_msra.py','train_factorial.py']:
  rc=subprocess.run([sys.executable,str(h/name)],cwd=str(h.parent.parent),env=env,stdout=f,stderr=subprocess.STDOUT).returncode
  if rc:break
(h/'pipeline_exit.json').write_text(json.dumps(dict(exit_code=rc,unix=time.time())),encoding='utf8')
sys.exit(rc)
