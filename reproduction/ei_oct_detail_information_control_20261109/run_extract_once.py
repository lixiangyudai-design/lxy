"""Serial one-shot extraction launcher; never retries or shuts down."""
from pathlib import Path
import sys,json,time,subprocess
h=Path(__file__).resolve().parent
with (h/'extract.log').open('x',encoding='utf-8') as f:
 p=subprocess.Popen([sys.executable,str(h/'extract_features.py')],stdout=f,stderr=subprocess.STDOUT)
 with (h/'launcher.json').open('x') as g:json.dump({'pid':p.pid,'unix':time.time()},g)
 code=p.wait()
with (h/'extract_exit.json').open('x') as f:json.dump({'exit_code':code,'unix':time.time()},f)
sys.exit(code)
