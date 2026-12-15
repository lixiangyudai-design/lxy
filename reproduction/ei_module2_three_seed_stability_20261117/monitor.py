from pathlib import Path
import sys,json,shlex,time
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'ei_upstream_excluded_single_chain_20261116'))
from bridge_request import request
remote='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+P.name
code='''from pathlib import Path
import json
p=Path(REMOTE);progress=[]
for line in (p/'controller.log').read_text().splitlines():
 try:progress.append(json.loads(line))
 except ValueError:pass
print(json.dumps(dict(complete=(p/'completed.json').exists(),failed=(p/'FAILED.json').exists(),seed1_done=(p/'seed1_done.json').exists(),seed2_done=(p/'seed2_done.json').exists(),last=progress[-1] if progress else None)))
'''.replace('REMOTE',repr(remote))
last=None;start=time.monotonic();index=0
while time.monotonic()-start<1500:
    r=request(dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(code),timeout=20),30)
    with (P/f'monitor_snapshot_{index:03d}.json').open('x',encoding='utf-8') as f:json.dump(r,f,indent=2)
    index+=1
    if r.get('exit_code')!=0:print(json.dumps(r),flush=True);break
    z=json.loads(r['stdout'])
    if z!=last:print(json.dumps(z),flush=True);last=z
    if z['complete'] or z['failed']:break
    time.sleep(20)
else:print('MONITOR_WINDOW_EXPIRED_NO_JOB_KILLED',flush=True)
