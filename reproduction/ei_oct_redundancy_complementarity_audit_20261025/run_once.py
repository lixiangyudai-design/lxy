"""Finite diagnostic launcher; no retries, training, or machine control."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
TASK=Path(__file__).resolve().parent
with (TASK/'run.log').open('x') as log:
    child=subprocess.Popen([sys.executable,'-u',str(TASK/'frozen_loo_probe.py')],cwd=str(TASK.parents[1]),env=dict(os.environ,EI_USE_SDPA='1'),stdout=log,stderr=subprocess.STDOUT)
    with (TASK/'launch.json').open('x') as f:json.dump(dict(pid=child.pid,time_unix=time.time(),kind='finite_frozen_diagnostic'),f)
    code=child.wait()
with (TASK/'exit.json').open('x') as f:json.dump(dict(exit_code=code,time_unix=time.time()),f)
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in TASK.iterdir() if p.is_file() and p.name!='server_result_SHA256.json'}
with (TASK/'server_result_SHA256.json').open('x') as f:json.dump(files,f,indent=2)
sys.exit(code)
