"""Launch one no-update precheck after resources connect; never launch training."""
from pathlib import Path
import json,shlex,hashlib
from request import request
H=Path(__file__).resolve().parent
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+H.name
STORAGE='/root/'+H.name
PY='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python'
def execute(code):
    r=request({'op':'exec','command':PY+' -c '+shlex.quote(code),'timeout':20},timeout=50)
    assert r.get('exit_code')==0,r
    return r
setup=f"""from pathlib import Path
import shutil,subprocess,json
p=Path({STORAGE!r});link=Path({REMOTE!r})
assert not p.exists() and not link.exists() and not link.is_symlink()
assert shutil.disk_usage('/root').free>1024**3
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
p.mkdir();link.symlink_to(p,target_is_directory=True)
print(json.dumps({{'fresh_storage':str(p),'GPU_idle':True}}))
"""
execute(setup)
for name in ['protocol_locked.json','FcaNet_layer.py','AUTHOR_LICENSE','gate.py','probe_ei.py']:
    r=request({'op':'put','local':str(H/name),'remote':REMOTE+'/'+name},timeout=55)
    assert r.get('status')=='verified' and r['sha256']==hashlib.sha256((H/name).read_bytes()).hexdigest(),r
start=f"""from pathlib import Path
import subprocess,os,json
p=Path({STORAGE!r})
assert not (p/'launch.json').exists()
with (p/'probe.log').open('xb') as f:
 child=subprocess.Popen([{PY!r},str(p/'probe_ei.py')],cwd=str(p),stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
s={{'PID':child.pid,'scope':'real training batch no-update interface/gradient precheck','training':False}}
with (p/'launch.json').open('x') as f:json.dump(s,f)
print(json.dumps(s))
"""
r=execute(start)
with (H/'launch_receipt.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=True))
