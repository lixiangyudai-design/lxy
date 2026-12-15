from pathlib import Path
import json,sys,time,subprocess
P=Path(__file__).resolve().parent
with (P/'job_started.json').open('x',encoding='utf-8') as f:json.dump(dict(unix=time.time(),stages=['extract','train','replay'],no_retries=True),f)
begin=time.monotonic()
for phase in ['extract','train','replay']:
    result=subprocess.run([sys.executable,str(P/'experiment.py'),phase],cwd=str(P.parents[1]))
    if result.returncode:
        with (P/'job_failed.json').open('x',encoding='utf-8') as f:json.dump(dict(failed_phase=phase,exit_code=result.returncode,no_retry=True),f)
        sys.exit(result.returncode)
with (P/'job_completed.json').open('x',encoding='utf-8') as f:json.dump(dict(state='COMPLETE_FIXED_PAIRED200_STOPPED',seconds=time.monotonic()-begin,Test=False,no_automatic_followup=True),f,indent=2)
