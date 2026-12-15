"""Ordinary one-shot launcher; no retry, scheduler, agent, or shutdown."""
from pathlib import Path
import sys,json,subprocess,time
h=Path(__file__).resolve().parent
with (h/'run.log').open('x',encoding='utf-8') as log:
 p=subprocess.Popen([sys.executable,str(h/'frozen_smoke.py')],stdout=log,stderr=subprocess.STDOUT)
 with (h/'launcher.json').open('x',encoding='utf-8') as f:json.dump({'child_pid':p.pid,'started':time.time()},f)
 code=p.wait()
with (h/'pipeline_exit.json').open('x',encoding='utf-8') as f:json.dump({'exit_code':code,'unix':time.time()},f)
sys.exit(code)
