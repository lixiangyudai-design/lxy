"""Transfer only the locked TOPCON subset, run original frozen CUDA path, retrieve eight-arm inputs."""
from pathlib import Path
import hashlib,json,shlex,sys

H=Path(__file__).resolve().parent
ORIG=H.parent/'ei_formal_Test_fixed8_20261116'
sys.path.insert(0,str(H.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as old
r=old.remote
r.transport.HERE=H
r.transport.BRIDGE=H
W=r.ROOT+'/reproduction/'+H.name

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def upload(name,path):
    ans=r.transport.request(dict(op='put',local=str(path),remote=W+'/'+name),timeout=360)
    assert ans.get('status')=='verified' and ans.get('sha256')==sha(path),ans
    print('verified',name,ans['bytes'],flush=True)

def init():
    # Require an actual verified password-authentication receipt before submitting commands.
    receipt=H/'ssh_receipts_persistent.jsonl'
    assert receipt.is_file() and any(json.loads(line).get('status')=='connected'
                                   for line in receipt.read_text().splitlines()),'Waiting for SSH authentication'
    plan=read(H/'external_protocol.json');pins=read(ORIG/'source_pins.json')
    assets=read(H/'transfer_manifest.json')
    assert sha(H/'topcon_locked_images.tar')==assets['archive_SHA256']
    for name,digest in plan['local_original_assets'].items():assert sha(ORIG/name)==digest,name
    out=r.execute(f"""
import hashlib,json,shutil,subprocess
from pathlib import Path
w=Path({W!r});root=Path({r.ROOT!r})
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not w.exists(),'external run directory already present'
assert shutil.disk_usage(root).free > 600*1024**2,'Insufficient workspace space'
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
for rel,expected in {pins['code_SHA256']!r}.items():assert sha(root/rel)==expected,rel
source=read(root/'reproduction/ei_dsmil_patch_interface_20261108/protocol.json'); ref=read(source['resume_reference']);cfg=read(source['configuration'])
assert sha(ref['base_checkpoint'])=={pins['base_checkpoint_SHA256']!r}
assert sha(ref['current_adapter_reference']['path'])=={pins['adapter_SHA256']!r}
assert all(Path(p).is_file() for p in [cfg['paths']['mapping_path'],cfg['training_params']['dinov2_b_ckpt']])
(w/'collections/topcon_external').mkdir(parents=True)
print(json.dumps(dict(base_checkpoint=ref['base_checkpoint'],adapter=ref['current_adapter_reference']['path'],
      available_bytes=shutil.disk_usage(w).free,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip())))
""")
    with (H/'server_preflight.json').open('x',encoding='utf-8') as f:f.write(out)
    print(out,flush=True)
    files=['export_external.py','external_protocol.json','cohort.json','image_manifest.json','transfer_manifest.json','topcon_locked_images.tar','collections/topcon_external/anno.txt']
    for name in files:upload(name,H/name)
    for name in ['source_pins.json','readout_preflight_passed.json']:upload(name,ORIG/name)
    print(r.execute(f"""
import json, os, subprocess, tarfile, shutil, hashlib
from pathlib import Path
w=Path({W!r})
src=w/'topcon_locked_images.tar'
with src.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=={assets['archive_SHA256']!r}
manifest=json.loads((w/'image_manifest.json').read_text())
dest=w/'images';dest.mkdir()
with tarfile.open(src) as archive:
    m=archive.getmembers()
    assert len(m)==len(manifest) and set(i.name for i in m)==set(manifest)
    for i in m:
        assert i.isfile() and i.size==manifest[i.name]['bytes']
        p=(dest/i.name).resolve();assert p.is_relative_to(dest.resolve())
        p.parent.mkdir(exist_ok=True)
        with archive.extractfile(i) as rf,p.open('xb') as wf:shutil.copyfileobj(rf,wf)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
args=[{r.PYTHON!r},'-B','-u',str(w/'export_external.py'),str(dest)]
with (w/'run.log').open('xb') as log:
    child=subprocess.Popen(args,cwd=str(w),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ|{{'EI_USE_SDPA':'1','PYTHONDONTWRITEBYTECODE':'1'}})
with (w/'launch.json').open('x') as f:json.dump(dict(pid=child.pid,args=args,images=len(m)),f)
print(child.pid)
"""),flush=True)

def status():
    print(r.execute(f"""
from pathlib import Path
import json,subprocess
w=Path({W!r})
if (w/'launch.json').is_file():
    pid=json.loads((w/'launch.json').read_text())['pid']
    print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout.strip())
    print((w/'run.log').read_text(errors='replace')[-4200:])
print('COMPLETE', (w/'frozen_upstream/completed.json').is_file())
"""))

def collect():
    files=['run.log','launch.json','frozen_upstream/started.json','frozen_upstream/completed.json','frozen_upstream/MSRA_ON.npz','frozen_upstream/MSRA_OFF.npz']
    x=json.loads(r.execute(f"""
import json,hashlib
from pathlib import Path
w=Path({W!r})
assert (w/'frozen_upstream/completed.json').is_file()
print(json.dumps({{n:hashlib.sha256((w/n).read_bytes()).hexdigest() for n in {files!r}}}))
"""))
    for n,d in x.items():
        p=H/n
        if not p.exists():
            ack=r.transport.request(dict(op='get',remote=W+'/'+n,local=str(p)),timeout=180)
            assert ack.get('status')=='downloaded',ack
        assert sha(p)==d,n
    with (H/'server_delivery.json').open('x',encoding='utf-8') as f:json.dump(x,f,indent=2)

if __name__=='__main__':{'launch':init,'status':status,'collect':collect}[sys.argv[1]]()