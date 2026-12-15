from pathlib import Path
import shlex,json,hashlib
from request import request
H=Path(__file__).resolve().parent;D=H/'multi_OCT_coverage'
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+H.name+'/multi_OCT_coverage'
STORAGE='/root/'+H.name+'/multi_OCT_coverage'
PY='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python'
def execute(code):
    r=request({'op':'exec','command':PY+' -c '+shlex.quote(code),'timeout':20},timeout=50)
    assert r.get('exit_code')==0,r
    return r
code=f"""from pathlib import Path
import json,subprocess
p=Path({STORAGE!r})
assert (p.parent/'completed.json').is_file() and not p.exists()
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
p.mkdir();print(json.dumps({{'fresh':True}}))
"""
execute(code)
for name in ['gate.py','FcaNet_layer.py','AUTHOR_LICENSE','protocol_locked.json','coverage_amendment.json','probe_ei.py']:
    r=request({'op':'put','local':str(D/name),'remote':REMOTE+'/'+name},timeout=55)
    assert r.get('status')=='verified' and r['sha256']==hashlib.sha256((D/name).read_bytes()).hexdigest(),r
code=f"""from pathlib import Path
import json,subprocess,os
p=Path({STORAGE!r})
assert not (p/'launch.json').exists()
with (p/'probe.log').open('xb') as f:
 child=subprocess.Popen([{PY!r},str(p/'probe_ei.py')],cwd=str(p),stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
s={{'PID':child.pid,'scope':'multi-OCT coverage supplement, zero updates','training':False}}
with (p/'launch.json').open('x') as f:json.dump(s,f)
print(json.dumps(s))
"""
r=execute(code)
with (D/'launch_receipt.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=True))
