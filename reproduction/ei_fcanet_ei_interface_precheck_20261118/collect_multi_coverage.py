from pathlib import Path
import json,shlex,time
from request import request
H=Path(__file__).resolve().parent;D=H/'multi_OCT_coverage'
REMOTE='/root/'+H.name+'/multi_OCT_coverage';PY='/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python'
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
with (D/('snapshot_'+str(time.time_ns())+'.json')).open('x',encoding='utf-8') as f:json.dump(s,f,ensure_ascii=False,indent=2)
if not (s['completed.json'] or s['failed.json']):
    print(json.dumps(dict(status='RUNNING',tail=s['log_tail']),ensure_ascii=True));raise SystemExit(0)
names=['started.json','probe.log']+(['completed.json','gradient_checks.csv','gradient_and_initial_outputs.npz'] if s['completed.json'] else ['failed.json'])
out=D/'verified_download';out.mkdir(exist_ok=True)
for name in names:
    if (out/name).exists():continue
    r=request({'op':'get','remote':REMOTE+'/'+name,'local':str(out/name)},timeout=55)
    assert r.get('status')=='downloaded',r
print(json.dumps(dict(status='PASS_STOPPED' if s['completed.json'] else 'FAILED_STOPPED',tail=s['log_tail']),ensure_ascii=True))
