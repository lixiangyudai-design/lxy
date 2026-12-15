"""Isolated upload, one GPU export and verified retrieval."""
from pathlib import Path
import hashlib
import json
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ei_module2_pretrain_final_audit_20261119'))
from transport import remote

remote.transport.HERE=HERE
remote.transport.BRIDGE=HERE.parent/'ei_legacy_three_module_topcon_external_20261123'
WORK=remote.ROOT+'/reproduction/'+HERE.name
FILES=('protocol.json','extract.py','collections/test79/anno.txt','collections/dev40/anno.txt')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def launch():
    remote.execute(f"""
from pathlib import Path
import shutil,subprocess
p=Path({WORK!r})
assert shutil.disk_usage(p.parent).free>100*1024**2
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
p.mkdir()
for role in ('test79','dev40'):
    (p/'collections'/role).mkdir(parents=True,exist_ok=True)
""")
    for name in FILES:
        path=HERE/name
        receipt=remote.transport.request(dict(op='put',local=str(path),remote=WORK+'/'+name))
        assert receipt['status']=='verified' and receipt['sha256']==sha(path)
    print(remote.execute(f"""
from pathlib import Path
import json,subprocess,sys
p=Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
cmd=[sys.executable,'-u',str(p/'extract.py')]
with (p/'export.log').open('xb') as stream:
    job=subprocess.Popen(cmd,cwd=p,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
with (p/'launch.json').open('x') as stream:
    json.dump(dict(pid=job.pid,command=cmd),stream)
print(job.pid)
"""))


def status():
    return remote.execute(f"""
from pathlib import Path
p=Path({WORK!r})
print('DONE' if (p/'export_complete.json').is_file() else 'FAIL' if (p/'failure.json').is_file() else 'ACTIVE')
if (p/'export.log').exists():print(chr(10).join((p/'export.log').read_text(errors='replace').splitlines()[-8:]))
""")


def retrieve():
    listing=json.loads(remote.execute(f"""
from pathlib import Path
import hashlib,json
p=Path({WORK!r})
names=('test79_responses.npz','dev40_responses.npz','launch.json','export.log','export_complete.json','failure.json')
print(json.dumps({{name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in names if (p/name).is_file()}}))
"""))
    dest=HERE/'server_results'
    dest.mkdir(exist_ok=True)
    for n,h in listing.items():
        target=dest/n
        if not target.exists():
            rec=remote.transport.request(dict(op='get',local=str(target),remote=WORK+'/'+n))
            assert rec['status']=='downloaded'
        assert sha(target)==h
    with (dest/'SHA256.json').open('x',encoding='utf8') as stream:
        json.dump(listing,stream,indent=2)
    print(listing)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='status':print(status())
    else:{'launch':launch,'retrieve':retrieve}[action]()

