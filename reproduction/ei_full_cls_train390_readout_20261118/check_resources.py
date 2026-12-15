from pathlib import Path
import json,shlex
from request import request
H=Path(__file__).resolve().parent
script="""from pathlib import Path
import json,subprocess,shutil
p=Path('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/ei_correction_calibration_protocol_20261118')
s={'source_exists':p.is_dir(),'EI_checkpoint_exists':(p/'checkpoints/EI/runs_0/best_model.pkl').is_file(),
   'cache_files':[{'name':q.name,'bytes':q.stat().st_size} for q in p.glob('*.npz')],
   'completed':json.loads((p/'stages/EI/completed.json').read_text()) if (p/'stages/EI/completed.json').is_file() else None,
   'free_disk':shutil.disk_usage(p).free}
r=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
s['GPU_processes']=r.stdout.strip();s['GPU_query_returncode']=r.returncode
print(json.dumps(s))
"""
r=request({'op':'exec','command':'/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -c '+shlex.quote(script),'timeout':20},timeout=50)
with (H/'resource_receipt.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(json.dumps(r,ensure_ascii=True))
