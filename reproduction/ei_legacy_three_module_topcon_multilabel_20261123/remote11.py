from pathlib import Path
import json,sys,hashlib
H=Path(__file__).resolve().parent
O=H.parent/'ei_legacy_three_module_topcon_external_20261123'
ORIG=H.parent/'ei_formal_Test_fixed8_20261116'
sys.path.insert(0,str(H.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as t
r=t.remote;r.transport.HERE=H;r.transport.BRIDGE=O
W=r.ROOT+'/reproduction/'+H.name
PRE=r.ROOT+'/reproduction/'+O.name
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def send(name,p):
    ans=r.transport.request(dict(op='put',local=str(p),remote=W+'/'+name),timeout=1200)
    assert ans.get('status')=='verified' and ans['sha256']==sha(p),ans
    print('verified',name,flush=True)
def start():
    out=r.execute(f"""
from pathlib import Path
import shutil,subprocess
p=Path({W!r});old=Path({PRE!r})
assert shutil.disk_usage(p.parent).free>950*1024**2
assert (old/'images').is_dir()
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
(p/'collections/topcon_frozen_export').mkdir(parents=True)
""")
    for name in ['export_external.py','external_protocol.json','transfer.json','cohort.json','collections/topcon_frozen_export/anno.txt']:
        send(name,H/name)
    send('image_manifest.json',H/'images.json')
    for name in ['source_pins.json','readout_preflight_passed.json']:send(name,ORIG/name)
    send('topcon_delta.tar',H/'topcon_delta.tar')
    print(r.execute(f"""
from pathlib import Path
import os,subprocess,json,tarfile,shutil
w=Path({W!r});old=Path({PRE!r})/'images'
m=json.loads((w/'transfer.json').read_text());dest=w/'images';dest.mkdir()
for name in m['reuse']:
    p=(dest/name).resolve();assert p.is_relative_to(dest)
    p.parent.mkdir(exist_ok=True)
    os.link(old/name,p)
with tarfile.open(w/'topcon_delta.tar') as tar:
    entries=tar.getmembers();assert sorted(x.name for x in entries)==m['new']
    for item in entries:
        p=(dest/item.name).resolve();assert item.isfile() and p.is_relative_to(dest)
        p.parent.mkdir(exist_ok=True)
        with tar.extractfile(item) as src,p.open('xb') as target:shutil.copyfileobj(src,target)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
args=[{r.PYTHON!r},'-B','-u',str(w/'export_external.py'),str(dest)]
with (w/'run.log').open('xb') as log:
    proc=subprocess.Popen(args,cwd=str(w),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ|{{'EI_USE_SDPA':'1','PYTHONDONTWRITEBYTECODE':'1'}})
with (w/'launch.json').open('x') as f:json.dump(dict(pid=proc.pid,args=args),f)
print(proc.pid)
"""),flush=True)
def status():
    print(r.execute(f"""
from pathlib import Path
import json,subprocess
w=Path({W!r})
if (w/'launch.json').exists():
    pid=json.loads((w/'launch.json').read_text())['pid']
    print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout)
    print((w/'run.log').read_text()[-3000:])
print('COMPLETED',(w/'frozen_upstream/completed.json').exists())
"""))
def collect():
    names=['run.log','launch.json','frozen_upstream/started.json','frozen_upstream/completed.json','frozen_upstream/MSRA_ON.npz','frozen_upstream/MSRA_OFF.npz']
    data=json.loads(r.execute(f"""
from pathlib import Path
import json,hashlib
w=Path({W!r})
print(json.dumps({{n:hashlib.sha256((w/n).read_bytes()).hexdigest() for n in {names!r}}}))
"""))
    for n,h in data.items():
        if not (H/n).exists():
            a=r.transport.request(dict(op='get',remote=W+'/'+n,local=str(H/n)),timeout=360)
            assert a.get('status')=='downloaded',a
        assert sha(H/n)==h
    with (H/'delivery.json').open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
if __name__=='__main__':dict(start=start,status=status,collect=collect)[sys.argv[1]]()