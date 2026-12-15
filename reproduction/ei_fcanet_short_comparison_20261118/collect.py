from pathlib import Path
import json,shlex,hashlib
from request import request
H=Path(__file__).resolve().parent
REMOTE='/root/ei_fcanet_short_comparison_20261118'
files=['completed.json','metrics.csv','per_class_metrics.csv','per_sample_changes.csv','freeze_checks.json','trained_full_vs_cached_forward.json','prefix_and_native_tail_equivalence.json','run.log','launch.json','started.json','fixed_training_batches.json']
for s in ['fit390','calibration97']:files += [s+'_cache_completed.json',s+'_metadata.npz']
for v in ['DC_ONLY','MULTISPECTRAL']:files += [v+'/'+f for f in ['step0_equivalence.json','step0000_predictions.npz','step0147_predictions.npz','training_loss.csv','gate_step0147.pt']]
script=f"""from pathlib import Path
import hashlib,json
p=Path({REMOTE!r});assert (p/'completed.json').exists() and not (p/'failed.json').exists()
files={files!r}
print(json.dumps({{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in files}}))
"""
r=request({'op':'exec','command':'/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -c '+shlex.quote(script),'timeout':20},timeout=50)
assert r.get('exit_code')==0,r
hashes=json.loads(r['stdout']);out=H/'verified_download';out.mkdir()
for n in files:
    target=out/n;target.parent.mkdir(parents=True,exist_ok=True)
    r=request({'op':'get','remote':REMOTE+'/'+n,'local':str(target)},timeout=55)
    assert target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==hashes[n],(n,r)
    print(json.dumps({'verified':n,'bytes':target.stat().st_size}),flush=True)
with (H/'download_verification.json').open('x',encoding='utf-8') as f:json.dump({'all_matched':True,'SHA256':hashes},f,indent=2)
