from pathlib import Path
import json,sys
H=Path.cwd()
sys.path.insert(0,str(H.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as t
r=t.remote;r.transport.HERE=H;r.transport.BRIDGE=H.parent/'ei_module2_b1_margin_replay_20261119'
data=r.execute("""
import subprocess,shutil,json
from pathlib import Path
paths=['/root','/root/autodl-tmp','/tmp','/dev/shm','/root/autodl-fs','/mnt','/workspace']
out={p:{'free_bytes':shutil.disk_usage(p).free,'device_id':Path(p).stat().st_dev} for p in paths if Path(p).is_dir()}
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True)
print(json.dumps(dict(paths=out,gpu=gpu.stdout.strip(),gpu_rc=gpu.returncode)))
""")
with (H/'server_resources.json').open('x',encoding='utf-8') as f:f.write(data)
print(data)