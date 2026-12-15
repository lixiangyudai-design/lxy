from pathlib import Path
import json,shlex,time
from request import request
H=Path(__file__).resolve().parent;REMOTE='/root/'+H.name
PY='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python'
code=f"""from pathlib import Path
import json
p=Path({REMOTE!r});s={{}}
for name in ['started.json','completed.json','failed.json']:
 s[name]=json.loads((p/name).read_text()) if (p/name).is_file() else None
s['log_tail']=(p/'probe.log').read_text()[-3500:] if (p/'probe.log').is_file() else None
print(json.dumps(s))
"""
r=request({'op':'exec','command':PY+' -c '+shlex.quote(code),'timeout':20},timeout=50)
assert r.get('exit_code')==0,r
s=json.loads(r['stdout'])
with (H/('snapshot_'+str(time.time_ns())+'.json')).open('x',encoding='utf-8') as f:json.dump(s,f,ensure_ascii=False,indent=2)
names=['started.json','probe.log']
if s['completed.json']:names+=['completed.json','gradient_checks.csv','gradient_and_initial_outputs.npz']
elif s['failed.json']:names+=['failed.json']
else:print(json.dumps(dict(status='RUNNING',tail=s['log_tail']),ensure_ascii=True));raise SystemExit(0)
d=H/'verified_download';d.mkdir(exist_ok=True)
for name in names:
    if (d/name).exists():continue
    r=request({'op':'get','remote':REMOTE+'/'+name,'local':str(d/name)},timeout=55)
    assert r.get('status')=='downloaded',r
print(json.dumps(dict(status='PASS_STOPPED' if s['completed.json'] else 'FAILED_STOPPED_NO_TRAINING',tail=s['log_tail']),ensure_ascii=True))
