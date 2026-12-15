"""Read-only monitoring of the one fixed run; never launches/retries training."""
from pathlib import Path
import subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
for iteration in range(600):
    result=subprocess.run([sys.executable,str(HERE/'check_progress.py')],capture_output=True,text=True,encoding='utf-8',errors='replace')
    if result.returncode:
        print(json.dumps(dict(monitor='READ_ONLY_QUERY_ERROR',detail=result.stderr[-500:])),flush=True)
    else:
        d=json.loads(result.stdout)
        stages={}
        for name,s in d['stages'].items():
            if s.get('complete'):stages[name]=dict(state='COMPLETE',updates=s['complete']['updates'],seconds=s['complete']['seconds'])
            elif s.get('last'):stages[name]=dict(state='TRAINING',step=int(s['last']['step']),loss=float(s['last']['loss']),seconds=float(s['last']['elapsed_seconds']))
            elif s.get('started'):stages[name]=dict(state='INITIALIZING')
        print(json.dumps(dict(stages=stages,GPU=d['GPU'],complete=d['completed'],failure_count=len(d['failures'])),ensure_ascii=True),flush=True)
        if d['failures']:
            print(json.dumps(dict(state='STOPPED_FAILURE',failures=d['failures'],tail=d['tail']),ensure_ascii=True),flush=True);sys.exit(2)
        if d['completed']:sys.exit(0)
    time.sleep(40)
raise RuntimeError('Monitoring bound reached; no training action taken')
