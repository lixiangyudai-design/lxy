"""Read only this job's receipts/logs through the existing authenticated bridge."""
from pathlib import Path
import json,sys,shlex,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116'))
from bridge_request import request
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+HERE.name
code='''from pathlib import Path
import json,os,subprocess
h=Path(DIR);status={}
for arm in ['S_SINGLE','M_MEAN']:
 d=h/arm;z={'started':(d/'started.json').exists(),'complete':(d/'completed.json').exists()}
 if (d/'training_loss.csv').exists():
  lines=(d/'training_loss.csv').read_text().splitlines();z['last_training_row']=lines[-1] if len(lines)>1 else None
 if (d/'completed.json').exists():z['receipt']=json.loads((d/'completed.json').read_text())
 status[arm]=z
events=[]
for line in (h/'process.log').read_text().splitlines():
 try:
  v=json.loads(line)
  if isinstance(v,dict) and 'phase' in v:events.append(v)
 except ValueError:pass
failed=[p.name for p in h.glob('FAILED*.json')]
print(json.dumps(dict(arms=status,events=events[-4:],complete=(h/'job_completed.json').exists(),failures=failed,
 tail=(h/'process.log').read_text()[-5000:] if failed else '',
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],text=True))))
'''.replace('DIR',repr(REMOTE))
r=request(dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(code),timeout=15),25)
assert r['exit_code']==0,r
status=json.loads(r['stdout']);stamp=time.time_ns()
(HERE/'monitor_receipts').mkdir(exist_ok=True)
with (HERE/'monitor_receipts'/f'{stamp}.json').open('x',encoding='utf-8') as f:json.dump(status,f,indent=2)
print(json.dumps(status,ensure_ascii=False))
