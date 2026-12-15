from pathlib import Path
import hashlib,json,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as old
r=old.remote
r.transport.HERE=H
# Use this session only; the authenticated bridge remains in its existing directory.
r.transport.BRIDGE=H.parent/'ei_module2_b1_margin_replay_20261119'
W=r.ROOT+'/reproduction/'+H.name
inputs={'export_held_slices.py':H/'export_held_slices.py',
        'original_protocol.json':H.parent/'ei_pre_int_oct_holdout122_20261118/protocol.json',
        'fixed_holdout122_scores.npz':H.parent/'ei_pre_int_oct_holdout122_20261118/fixed_holdout122_scores.npz',
        'protocol.json':H/'protocol.json'}
if sys.argv[1]=='launch':
    print(r.execute(f"""
from pathlib import Path
import subprocess
w=Path({W!r})
assert (w.parent/'ei_correction_calibration_protocol_20261118/collections/development122/anno.txt').is_file()
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU in use'
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used','--format=csv,noheader'],text=True).strip())
w.mkdir()
"""))
    for name,path in inputs.items():
        receipt=r.transport.request(dict(op='put',local=str(path),remote=W+'/'+name))
        assert receipt['status']=='verified' and receipt['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    print(r.execute(f"""
from pathlib import Path
import subprocess,json
w=Path({W!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
args=[{r.PYTHON!r},'-B','-u',str(w/'export_held_slices.py')]
with (w/'run.log').open('xb') as f:
    c=subprocess.Popen(args,cwd=str(w),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
with (w/'launch.json').open('x') as f:json.dump(dict(pid=c.pid,args=args),f)
print(c.pid)
"""))
elif sys.argv[1]=='status':
    print(r.execute(f"""
from pathlib import Path
import subprocess,json
w=Path({W!r}); pid=json.loads((w/'launch.json').read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout.strip())
print((w/'run.log').read_text(errors='replace')[-3800:])
print('completed', (w/'completion.json').exists())
"""))
elif sys.argv[1]=='get':
    dd=H/'server_results';dd.mkdir(exist_ok=True)
    files=['run.log','launch.json','started.json','completion.json','holdout122_per_slice_logits.npz']
    shown=json.loads(r.execute(f"""
from pathlib import Path
import json,hashlib
w=Path({W!r})
print(json.dumps({{k:hashlib.sha256((w/k).read_bytes()).hexdigest() for k in {files!r}}}))
"""))
    for k,h in shown.items():
        p=dd/k
        receipt=r.transport.request(dict(op='get',remote=W+'/'+k,local=str(p)))
        assert receipt['status']=='downloaded' and hashlib.sha256(p.read_bytes()).hexdigest()==h
    with (dd/'SHA256.json').open('x',encoding='utf-8') as f:json.dump(shown,f,indent=2)