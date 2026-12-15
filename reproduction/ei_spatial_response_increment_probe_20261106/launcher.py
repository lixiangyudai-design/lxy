"""One frozen export invocation; record exit, never retry or train."""
from pathlib import Path
import json,os,subprocess,sys,time
H=Path(__file__).resolve().parent
with (H/'launcher_started.json').open('x',encoding='utf-8') as f:
    json.dump(dict(pid=os.getpid(),unix=time.time(),scope='One frozen export only'),f)
env=dict(os.environ,EI_USE_SDPA='1',PYTHONDONTWRITEBYTECODE='1')
with (H/'run.log').open('xb') as out:
    p=subprocess.run([sys.executable,'-B','-u',str(H/'extract_frozen_maps.py')],env=env,stdout=out,stderr=subprocess.STDOUT)
with (H/'pipeline_exit.json').open('x',encoding='utf-8') as f:
    json.dump(dict(exit_code=p.returncode,unix=time.time(),no_retry=True),f)
