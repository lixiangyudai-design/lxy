"""One ordinary finite experiment launcher. Never retries or extends budget."""
from pathlib import Path
import json,os,subprocess,sys,time
HERE=Path(__file__).resolve().parent
with (HERE/'run.log').open('x') as log:
    child=subprocess.Popen([sys.executable,'-u',str(HERE/'screen.py')],cwd=str(HERE.parents[1]),
        env=dict(os.environ,EI_USE_SDPA='1'),stdout=log,stderr=subprocess.STDOUT)
    with (HERE/'launch.json').open('x') as f:json.dump(dict(pid=child.pid,time_unix=time.time(),max_updates=147,kind='single_fixed_ABMIL_group'),f)
    code=child.wait()
with (HERE/'exit.json').open('x') as f:json.dump(dict(exit_code=code,time_unix=time.time()),f)
sys.exit(code)
