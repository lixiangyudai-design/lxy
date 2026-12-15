from pathlib import Path
import sys,json,shlex,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ei_upstream_excluded_single_chain_20261116'))
from bridge_request import request

CODE=r'''
from pathlib import Path
import json,csv,subprocess,time
p=Path('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified')
data={'unix':time.time(),'stages':{},'completed':(p/'chain_completed.json').exists()}
for stage in ['CFP','OCT','EI','MSRA']:
 d=p/'stages'/stage; entry={}
 if (d/'started.json').exists():entry['started']=json.loads((d/'started.json').read_text())
 if (d/'training_loss.csv').exists():
  text=(d/'training_loss.csv').read_text();lines=text.splitlines()
  if text and not text.endswith('\n'):lines=lines[:-1]
  if len(lines)>1:entry['last']=dict(zip(lines[0].split(','),lines[-1].split(',')))
 if (d/'completed.json').exists():entry['complete']=json.loads((d/'completed.json').read_text())
 data['stages'][stage]=entry
data['failures']=[{'file':f.name,'data':json.loads(f.read_text())} for f in p.glob('FAILED_*.json')]
data['GPU']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
log=p/'gpu_chain.log'
data['tail']=log.read_text(errors='replace')[-1800:] if log.exists() else ''
print(json.dumps(data))
'''

if __name__=='__main__':
    r=request(dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(CODE),timeout=30),45)
    if r.get('exit_code')!=0:raise RuntimeError(r)
    data=json.loads(r['stdout'])
    folder=HERE/'progress_snapshots';folder.mkdir(exist_ok=True)
    with (folder/f'{time.time_ns()}.json').open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
    print(json.dumps(data,ensure_ascii=True))
