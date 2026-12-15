from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

work = Path(__file__).resolve().parent
assert shutil.disk_usage(work).free > 200*1024**2
active = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not active, ('GPU occupied', active)
with (work/'run.log').open('xb') as log:
    command = [sys.executable,'-u',str(work/'run_backbone.py')]
    job = subprocess.Popen(command,cwd=work,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (work/'launch.json').open('x') as file:
    json.dump(dict(pid=job.pid, command=command, time_unix=time.time(),
                   script_SHA256={name:hashlib.sha256((work/name).read_bytes()).hexdigest()
                                  for name in ('protocol.json','run_backbone.py','fit_candidate.py')}),file)
print(job.pid)

