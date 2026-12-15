"""Single ordinary process launcher; no retries or follow-on experiment."""
import os,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;phase=sys.argv[1]
assert phase in ['prepare','run']
env=dict(os.environ,EI_USE_SDPA='1',PYTHONUNBUFFERED='1')
with (P/(phase+'.log')).open('x') as log:
    child=subprocess.Popen([sys.executable,str(P/'experiment.py'),phase],cwd=P.parents[1],stdout=log,stderr=subprocess.STDOUT,env=env)
    (P/(phase+'.pid')).write_text(str(child.pid))
    result=child.wait()
    with (P/(phase+'.exit')).open('x') as f:f.write(str(result)+'\n')
    os.sync()
