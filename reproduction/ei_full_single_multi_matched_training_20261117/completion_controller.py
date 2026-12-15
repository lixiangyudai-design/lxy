"""Supervise the already-running pair, then verify/download/report automatically.

Never starts/restarts training or changes the locked configuration.
Live status and controller stdout logs are intentionally excluded from final sums.
"""
from pathlib import Path
import subprocess,sys,json,time,os,traceback,hashlib
os.environ['PYTHONIOENCODING']='utf-8'
HERE=Path(__file__).resolve().parent

def status(value):
    value=dict(time_unix=time.time(),**value)
    with (HERE/'controller_status.json').open('w',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    print(json.dumps(value,ensure_ascii=True),flush=True)
def run(name):
    p=subprocess.run([sys.executable,'-B',str(HERE/name)],cwd=HERE.parents[1],capture_output=True,text=True,encoding='utf-8')
    if p.returncode!=0:raise RuntimeError(name+' failed: '+p.stdout+'\n'+p.stderr)
    return p.stdout

try:
    with (HERE/'controller_started.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),unix=time.time(),scope='MONITOR_ALREADY_RUNNING_PAIR_ONLY'),f)
    while True:
        s=json.loads(run('monitor.py'))
        status(dict(phase='TRAINING',arms=s['arms'],failures=s['failures'],gpu=s['gpu']))
        if s['failures']:
            with (HERE/'controller_terminal.json').open('x',encoding='utf-8') as f:json.dump(dict(state='TRAINING_FAILED_NO_RETRY',evidence=s),f,indent=2)
            raise RuntimeError('Training failure; no retry or follow-up')
        if s['complete']:break
        time.sleep(45)
    status(dict(phase='DOWNLOADING_VERIFIED_FIXED_ENDPOINTS'))
    download=run('download_results.py')
    with (HERE/'controller_terminal.json').open('x',encoding='utf-8') as f:
        json.dump(dict(state='BOTH_TRAINING_ENDPOINTS_AND_DOWNLOAD_COMPLETE',download_receipt=download,no_automatic_followup=True),f,indent=2)
    status(dict(phase='INDEPENDENT_METRIC_RECOMPUTATION'))
    arithmetic=run('aggregate_results.py')
    passed=0
    for line in (HERE/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
        passed+=1
    status(dict(phase='COMPLETE_AND_HASH_VERIFIED',report=str(HERE/'原EI单图与多OCT完整训练匹配报告.md'),
                manifest_files=passed,analysis=arithmetic,no_training_or_evaluation_followup=True))
except Exception:
    status(dict(phase='STOPPED_NO_AUTOMATIC_RETRY',traceback=traceback.format_exc()))
    raise
