"""Read-only snapshot of the task-owned server pipeline and validation logs."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

CODE=Path(__file__).resolve().parents[1]
TASK=CODE.parent
report={'snapshot_at':datetime.now().astimezone().isoformat(),'task_root':str(TASK)}
active=CODE/'reproduction/active_pipeline.json'
pipeline=json.loads(active.read_text()) if active.exists() else {'name':'seed0','pid_file':'logs/seed0.pid','exit_file':'logs/seed0.exit','log':'logs/seed0.log'}
report['pipeline']=pipeline['name']
pidfile=TASK/pipeline['pid_file'];exitfile=TASK/pipeline['exit_file']
pid=int(pidfile.read_text().strip()) if pidfile.exists() and pidfile.read_text().strip() else None
alive=False
if pid:
    try:os.kill(pid,0);alive=True
    except ProcessLookupError:pass
report.update({'pipeline_pid':pid,'pipeline_alive':alive,'pipeline_exit_code':int(exitfile.read_text()) if exitfile.exists() else None})
current=CODE/'reproduction/current_training.json'
report['current_stage']=json.loads(current.read_text()) if current.exists() else None
completed_roots=pipeline.get('completed_roots',['code/reproduction/completed'])
report['completed_stages']=[json.loads(p.read_text()) for root in completed_roots for p in sorted((TASK/root).rglob('*.json'))]
policy=CODE/'reproduction/server_policy.json'
report['server_policy']=json.loads(policy.read_text()) if policy.exists() else None
report['training_logs']=[]
log_paths=[p for root in pipeline.get('output_roots',['out']) for p in sorted((TASK/root).rglob('log.csv'))]
for path in log_paths:
    with path.open() as f:rows=list(csv.DictReader(f))
    val=[r for r in rows if r.get('valid/ap')]
    train=[r for r in rows if r.get('train/loss')]
    report['training_logs'].append({'path':str(path),'training_iterations':len(train),
        'latest_training':train[-1] if train else None,'latest_validation':val[-1] if val else None,
        'best_validation_mAP':max(float(r['valid/ap']) for r in val) if val else None})
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True)
report['gpu']=gpu.stdout.strip()
log=TASK/pipeline['log']
report['latest_console_lines']=log.read_text(errors='replace').splitlines()[-5:] if log.exists() else []
print(json.dumps(report,indent=2))
