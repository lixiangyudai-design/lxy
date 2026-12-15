"""Read-only CPU verification of server-only cache and retained inputs after screen."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
import torch

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]))
from reproduction.shared_gate_control_20261019 import tensor_hash
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()

torch.set_num_threads(4)
assert (P/'logs/run.exit').read_text().strip()=='0'
assert read(P/'run/completed.json')['state']=='completed'
pid=read(P/'run/started.json')['pid']
assert not (Path('/proc')/str(pid)).exists(),'Actual training Python still exists'
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
for manifest in ['source_manifest','image_manifest','cache_manifest']:
    values=read(P/f'prepare/{manifest}.json')
    assert all(sha(p)==h for p,h in values.items()),manifest
mm=np.load(P/'cache/train_tokens.npy',mmap_mode='r',allow_pickle=False)
meta=torch.load(P/'cache/metadata.pt',map_location='cpu',weights_only=True)
for i in range(len(mm)):
    assert hashlib.sha256(mm[i].tobytes()).hexdigest()==meta['train']['row_sha256'][i]
val=np.load(P/'cache/val_tokens.npy',mmap_mode='r',allow_pickle=False)
for i in range(len(val)):
    assert hashlib.sha256(val[i].tobytes()).hexdigest()==meta['val']['row_sha256'][i]
probes=[]
for line in (P/'run/paired_training.jsonl').read_text().splitlines():
    row=json.loads(line)
    if 'actual_full_input_sha256' in row:
        x=torch.from_numpy(np.array(mm[row['indices']],copy=True))
        assert tensor_hash([('tokens',x)])==row['actual_full_input_sha256']
        probes.append(row['iteration'])
result={'state':'passed','training_python_exited':True,'GPU_compute_empty':True,
        'all_source_image_cache_SHA_verified':True,'all689_cache_rows_SHA_verified':True,
        'actual_shared_input_probes_verified':probes,'CPU_only_no_inference':True,
        'server_kept_on':True}
with (P/'server_post_verification.json').open('x') as f:json.dump(result,f,indent=2)
os.sync()
print(json.dumps(result))
