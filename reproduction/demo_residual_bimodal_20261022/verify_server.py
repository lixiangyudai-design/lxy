"""CPU-only post-run audit; no model inference and no changes to training inputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.branch_diagnostic_20261019 import sha,read,save,now
from reproduction.shared_gate_control_20261019 import tensor_hash
torch.set_num_threads(4)
assert (P/'logs/run.exit').read_text().strip()=='0'
assert read(P/'run/completed.json')['state']=='completed'
pid=read(P/'run/started.json')['pid'];assert not (Path('/proc')/str(pid)).exists()
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
for manifest in ['source_manifest','logit_cache_manifest']:
    assert all(sha(p)==h for p,h in read(P/f'prepare/{manifest}.json').items()),manifest
cfg=read(P/'protocol.json');ref=read(ROOT/cfg['baseline_reference'])
full=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
r=torch.load(P/'prepare/frozen_readout.pt',map_location='cpu',weights_only=True)['state_dict']
for i in [0,1]:
    for key in ['weight','bias']:
        assert torch.equal(r[f'fc.{i}.{key}'],full[f'second_backbones.{i}.fc.{key}'])
for key in ['weight','bias']:assert torch.equal(r[f'route.{key}'],full[f'route.{key}'])
assert tensor_hash(r.items())==read(P/'prepare/initialization.json')['frozen_readout_state_sha256']
assert sha(P/'initial_residual.pt')==read(P/'prepare/initialization.json')['file_sha256']
old=ROOT/cfg['cache_source'];meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True)
tokens=np.load(old/'cache/train_tokens.npy',mmap_mode='r',allow_pickle=False)
logits=np.load(P/'cache/train_ei_logits.npy',allow_pickle=False)
probes=[]
for line in (P/'run/training.jsonl').read_text().splitlines():
    row=json.loads(line)
    if 'actual_input_sha256' in row:
        x=torch.from_numpy(np.array(tokens[row['indices']],copy=True))
        b=torch.from_numpy(logits[row['indices']].copy())
        assert tensor_hash([('tokens',x),('ei_logits',b)])==row['actual_input_sha256']
        probes.append(row['iteration'])
save(P/'server_post_verification.json',{'state':'passed','time':now(),'CPU_only_no_inference':True,
    'actual_training_python_exited':True,'GPU_compute_empty':True,'source_cache_images_SHA_verified':True,
    'frozen_readout_exact_original_checkpoint':True,'initial_state_SHA_unchanged':True,
    'actual_input_probes_verified':probes,'server_kept_on':True,'no_Test':True})
os.sync();print(json.dumps(read(P/'server_post_verification.json')))
