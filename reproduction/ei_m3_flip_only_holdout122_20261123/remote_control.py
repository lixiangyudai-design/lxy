"""Run the locked single holdout export on the authenticated same-chain server."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ei_module2_pretrain_final_audit_20261119'))
from transport import remote

remote.transport.HERE = HERE
remote.transport.BRIDGE = HERE.parent/'ei_legacy_three_module_topcon_external_20261123'
WORK = remote.ROOT+'/reproduction/'+HERE.name


def launch():
    remote.execute(f"""
from pathlib import Path
import shutil, subprocess
work=Path({WORK!r})
assert shutil.disk_usage(work.parent).free>100*1024**2
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not apps,apps
work.mkdir()
""")
    for name in ('protocol.json','extract.py'):
        local = HERE/name
        answer = remote.transport.request(dict(op='put',local=str(local),remote=WORK+'/'+name))
        assert answer['status']=='verified' and answer['sha256']==hashlib.sha256(local.read_bytes()).hexdigest(),answer
    print(remote.execute(f"""
from pathlib import Path
import json, shutil, subprocess, sys
work=Path({WORK!r})
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not active,active
with (work/'export.log').open('xb') as stream:
    cmd=[sys.executable,'-u',str(work/'extract.py')]
    job=subprocess.Popen(cmd,cwd=work,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
with (work/'launch.json').open('x') as stream:
    json.dump(dict(pid=job.pid,command=cmd),stream)
print(job.pid)
"""))


def status():
    return remote.execute(f"""
from pathlib import Path
p=Path({WORK!r})
if not p.exists(): print('NOT_LAUNCHED')
elif not (p/'export.log').exists(): print('PREPARED')
else:
    print('DONE' if (p/'export_complete.json').is_file() else 'FAIL' if (p/'failure.json').is_file() else 'ACTIVE')
    print(chr(10).join((p/'export.log').read_text(errors='replace').splitlines()[-7:]))
""")


def retrieve():
    listing = json.loads(remote.execute(f"""
from pathlib import Path
import hashlib, json
p=Path({WORK!r})
names=('launch.json','export.log','export_complete.json','failure.json','development122_responses.npz')
print(json.dumps({{name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in names if (p/name).is_file()}}))
"""))
    target = HERE/'server_results'
    target.mkdir(exist_ok=True)
    for name,digest in listing.items():
        dest = target/name
        if not dest.exists():
            ans = remote.transport.request(dict(op='get',local=str(dest),remote=WORK+'/'+name))
            assert ans['status']=='downloaded',ans
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
    with (target/'SHA256.json').open('x',encoding='utf8') as stream:
        json.dump(listing,stream,indent=2)
    print(listing)


if __name__=='__main__':
    command=sys.argv[1]
    if command=='status':
        print(status())
    else:
        {'launch':launch,'retrieve':retrieve}[command]()

