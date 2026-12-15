"""Small read-only active-process and receipt snapshot."""
import json
from pathlib import Path
ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017');OUT=ROOT/'code/reproduction/fusion_gradient_repair_20261021'
r={}
for arm in ['control','repair']:
    p=OUT/arm
    if not (p/'started.json').exists():continue
    s=json.loads((p/'started.json').read_text());proc=Path('/proc')/str(s['pid'])
    v=sorted(p.glob('validation_step*.json'));status=sorted(p.glob('status_step*.json'))
    x={'pid':s['pid'],'process_exists':proc.exists(),'failed':(p/'failed.json').exists(),'completed':(p/'completed.json').exists()}
    if proc.exists():
        x['cmdline']=(proc/'cmdline').read_bytes().decode().replace('\0',' ');x['state']=(proc/'stat').read_text().split(') ')[1].split()[0]
        assert 'fusion_gradient_screen_20261021.py '+arm in x['cmdline'] and x['state']!='Z'
    if status:x['last_status']=json.loads(status[-1].read_text())
    if v:
        z=json.loads(v[-1].read_text());x['last_validation']={'step':z['iteration'],**{k:z['metrics'][k] for k in ['mAP','mS2']}}
    r[arm]=x
exitfile=ROOT/'logs/fusion_gradient_paired_20261021.exit'
r['exit']=exitfile.read_text().strip() if exitfile.exists() else None
r['comparison_completed']=(OUT/'comparison/completed.json').exists()
print(json.dumps(r))
