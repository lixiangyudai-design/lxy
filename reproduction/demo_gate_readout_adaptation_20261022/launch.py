import sys,subprocess,os
from pathlib import Path
p=Path(__file__).resolve().parent;phase=sys.argv[1]
with (p/(phase+'.log')).open('x') as log:
 c=subprocess.Popen([sys.executable,str(p/'experiment.py'),phase],cwd=p.parents[1],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,EI_USE_SDPA='1',PYTHONUNBUFFERED='1'))
 (p/(phase+'.pid')).write_text(str(c.pid));code=c.wait()
 with (p/(phase+'.exit')).open('x') as out:out.write(str(code))
 os.sync()
