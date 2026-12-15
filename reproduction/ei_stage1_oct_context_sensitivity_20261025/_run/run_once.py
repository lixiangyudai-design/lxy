"""Finite diagnostic launcher. No retries, optimizer, or machine shutdown."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
OUT=Path(__file__).resolve().parent;TASK=OUT.parent
with (OUT/'run.log').open('x') as log:
 child=subprocess.Popen([sys.executable,'-u',str(OUT/'probe.py')],cwd=str(TASK.parents[1]),env=dict(os.environ,EI_USE_SDPA='1'),stdout=log,stderr=subprocess.STDOUT)
 with (OUT/'launch.json').open('x') as f:json.dump(dict(pid=child.pid,time_unix=time.time(),kind='finite_frozen_context_sensitivity'),f)
 code=child.wait()
with (OUT/'exit.json').open('x') as f:json.dump(dict(exit_code=code,time_unix=time.time()),f)
manifest={p.relative_to(TASK).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in TASK.rglob('*') if p.is_file() and p.name!='server_payload_SHA256.json'}
with (OUT/'server_payload_SHA256.json').open('x') as f:json.dump(manifest,f,indent=2)
sys.exit(code)
