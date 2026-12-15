import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as old
r=old.remote
r.transport.HERE=HERE
r.transport.BRIDGE=HERE
WORK=f'{r.ROOT}/reproduction/{HERE.name}'
NAMES=['replay.log','launch.json','replay.py','b1_fit390_summary.json','b1_fit390_per_record.csv']
if sys.argv[1]=='launch':
    print(r.execute(f'''
import subprocess, json
from pathlib import Path
w=Path({WORK!r})
original=Path({old.WORK!r})
assert all((original/'results'/n).is_file() for n in ('cache_integrity.json','trial_completion.json','B1_step0049.pt'))
assert all((Path({old.STORE!r})/n).is_file() for n in ('train_patches.npy','train_base.npz'))
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used','--format=csv,noheader'],text=True).strip())
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU occupied'
w.mkdir()
'''))
    local=HERE/'replay.py'
    res=r.transport.request({'op':'put','local':str(local),'remote':f'{WORK}/replay.py'})
    digest=hashlib.sha256(local.read_bytes()).hexdigest()
    assert res['status']=='verified' and res['sha256']==digest
    print(r.execute(f'''
import subprocess, json, os, hashlib
from pathlib import Path
w=Path({WORK!r})
assert hashlib.sha256((w/'replay.py').read_bytes()).hexdigest()=={digest!r}
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU occupied'
args=[{r.PYTHON!r},'-B','-u',str(w/'replay.py')]
with (w/'replay.log').open('xb') as log:
    child=subprocess.Popen(args,cwd=str(w),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ|{{'PYTHONDONTWRITEBYTECODE':'1'}})
with (w/'launch.json').open('x') as f: json.dump(dict(pid=child.pid,argv=args),f)
print(child.pid)
'''))
elif sys.argv[1]=='status':
    print(r.execute(f'''
import subprocess, json
from pathlib import Path
w=Path({WORK!r}); pid=json.loads((w/'launch.json').read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout.strip())
print((w/'replay.log').read_text(errors='replace')[-8000:])
print('summary_exists', (w/'b1_fit390_summary.json').exists())
'''))
elif sys.argv[1]=='download':
    hashes=json.loads(r.execute(f'''
import hashlib,json
from pathlib import Path
w=Path({WORK!r})
print(json.dumps({{name:hashlib.sha256((w/name).read_bytes()).hexdigest() for name in {NAMES!r}}}))
'''))
    d=HERE/'server_results'; d.mkdir(exist_ok=True)
    for name,h in hashes.items():
        p=d/name
        if not p.exists():
            res=r.transport.request({'op':'get','remote':f'{WORK}/{name}','local':str(p)})
            assert res['status']=='downloaded'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    with (d/'source_SHA256.json').open('x',encoding='utf-8') as f: json.dump(hashes,f,indent=2)
    print(hashes)