"""Inspect/export completion and download only this task's frozen390 artifacts."""
from pathlib import Path
import json,shlex,hashlib,time
from request import request
H=Path(__file__).resolve().parent;REMOTE='/root/'+H.name
PY='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python'
script=f"""from pathlib import Path
import json,os
p=Path({REMOTE!r});s={{}}
for n in ['export_completed.json','export_failed.json','launch.json']:
 s[n]=json.loads((p/n).read_text()) if (p/n).is_file() else None
s['log_tail']=(p/'export.log').read_text()[-5000:] if (p/'export.log').is_file() else None
print(json.dumps(s))
"""
r=request({'op':'exec','command':PY+' -c '+shlex.quote(script),'timeout':20},timeout=50)
assert r.get('exit_code')==0,r
s=json.loads(r['stdout'])
with (H/('export_snapshot_'+str(time.time_ns())+'.json')).open('x',encoding='utf-8') as f:json.dump(s,f,ensure_ascii=False,indent=2)
if s['export_failed.json']:raise RuntimeError(s['export_failed.json'])
if s['export_completed.json']:
    d=H/'verified_download';d.mkdir(exist_ok=True)
    for name in ['train390_outputs.npz','export_completed.json','export_started.json','export.log']:
        target=d/name
        if target.exists():continue
        r=request({'op':'get','remote':REMOTE+'/'+name,'local':str(target)},timeout=55)
        assert r.get('status')=='downloaded',r
    cp=hashlib.sha256((d/'train390_outputs.npz').read_bytes()).hexdigest()
    assert cp==s['export_completed.json']['cache_SHA256']
    print(json.dumps(dict(status='COMPLETE_DOWNLOADED_SHA256_PASS',cache_SHA256=cp),ensure_ascii=True))
else:print(json.dumps(dict(status='EXPORT_RUNNING',tail=s['log_tail']),ensure_ascii=True))
