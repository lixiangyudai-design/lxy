from pathlib import Path
import json,shlex
from request import request
H=Path(__file__).resolve().parent
code="""from pathlib import Path
import json,subprocess,shutil
r=Path('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction')
s={'checkpoint':(r/'ei_correction_calibration_protocol_20261118/checkpoints/EI/runs_0/best_model.pkl').is_file(),
'train390_cache':Path('/root/ei_full_cls_train390_readout_20261118/train390_outputs.npz').is_file(),
'system_free':shutil.disk_usage('/root').free,'data_free':shutil.disk_usage('/root/autodl-tmp').free}
p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
s['GPU_processes']=p.stdout.strip();s['query_exit_code']=p.returncode
print(json.dumps(s))
"""
r=request({'op':'exec','command':'/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -c '+shlex.quote(code),'timeout':20},timeout=50)
with (H/'resource_receipt.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=True))
