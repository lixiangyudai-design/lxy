from pathlib import Path
import json,shlex,time
from request import request
H=Path(__file__).resolve().parent
script="""from pathlib import Path
import json,subprocess
p=Path('/root/ei_fcanet_short_comparison_20261118')
r={'receipts':{}}
for n in ['failed.json','completed.json','fit390_cache_completed.json','calibration97_cache_completed.json','prefix_and_native_tail_equivalence.json','DC_ONLY/step0_equivalence.json','MULTISPECTRAL/step0_equivalence.json']:
 if (p/n).exists():
  v=json.loads((p/n).read_text())
  if n=='completed.json':v.pop('input_SHA256',None)
  r['receipts'][n]=v
r['log_tail']=(p/'run.log').read_text()[-6500:]
r['gpu']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
print(json.dumps(r))
"""
r=request({'op':'exec','command':'/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -c '+shlex.quote(script),'timeout':20},timeout=50)
with (H/('snapshot_'+str(time.time_ns())+'.json')).open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=True))
