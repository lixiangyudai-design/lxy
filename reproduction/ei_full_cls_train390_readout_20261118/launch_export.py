from pathlib import Path
import sys,json,shlex,hashlib
from request import request
H=Path(__file__).resolve().parent
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+H.name
STORAGE='/root/'+H.name
PY='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python'
def execute(script):
    r=request({'op':'exec','command':PY+' -c '+shlex.quote(script),'timeout':25},timeout=55)
    assert r.get('exit_code')==0,r
    return r
setup=f"""from pathlib import Path
import json
p=Path({STORAGE!r});link=Path({REMOTE!r})
assert not p.exists() and not link.exists() and not link.is_symlink()
p.mkdir();link.symlink_to(p,target_is_directory=True)
print(json.dumps({{'storage':str(p),'link':str(link),'fresh':True}}))
"""
print(json.dumps(execute(setup)),flush=True)
for name in ['protocol_locked.json','export_train390.py']:
    r=request({'op':'put','local':str(H/name),'remote':REMOTE+'/'+name},timeout=55)
    assert r.get('status')=='verified' and r['sha256']==hashlib.sha256((H/name).read_bytes()).hexdigest(),r
    print(json.dumps(r),flush=True)
script=f"""from pathlib import Path
import subprocess,json,os
p=Path({STORAGE!r})
assert not (p/'launch.json').exists()
with (p/'export.log').open('xb') as f:
 child=subprocess.Popen([{PY!r},str(p/'export_train390.py')],cwd=str(p),stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
value={{'PID':child.pid,'task':'frozen train390 features only','original_model_training':False,'storage':str(p)}}
with (p/'launch.json').open('x') as f:json.dump(value,f)
print(json.dumps(value))
"""
r=execute(script)
with (H/'export_launch_receipt.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r),flush=True)
