from pathlib import Path
import json,hashlib,sys
H=Path(__file__).resolve().parent
ORIG=H.parent/'ei_formal_Test_fixed8_20261116'
sys.path.insert(0,str(H.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as t
r=t.remote;r.transport.HERE=H;r.transport.BRIDGE=H.parent/'ei_legacy_three_module_topcon_external_20261123'
W=r.ROOT+'/reproduction/'+H.name
def fname_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exec_(code):return r.execute(code)
def launch():
 print(exec_(f"""
from pathlib import Path
import subprocess
w=Path({W!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU occupied'
w.mkdir()
"""),flush=True)
 for name,folder in [('export_dev79.py',H),('protocol.json',H),('source_pins.json',ORIG),('readout_preflight_passed.json',ORIG)]:
  res=r.transport.request(dict(op='put',local=str(folder/name),remote=W+'/'+name),timeout=110)
  assert res.get('status')=='verified' and res.get('sha256')==fname_sha(folder/name),res
 print(exec_(f"""
from pathlib import Path
import subprocess,json,os
w=Path({W!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
args=[{r.PYTHON!r},'-B','-u',str(w/'export_dev79.py')]
with (w/'run.log').open('xb') as f:proc=subprocess.Popen(args,cwd=str(w),stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ|{{'EI_USE_SDPA':'1','PYTHONDONTWRITEBYTECODE':'1'}})
with (w/'launch.json').open('x') as f:json.dump(dict(pid=proc.pid,args=args),f)
print(proc.pid)
"""),flush=True)
def status():
 print(exec_(f"""
from pathlib import Path
import subprocess,json
w=Path({W!r});pid=json.loads((w/'launch.json').read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout.strip())
print((w/'run.log').read_text()[-2700:])
print('complete',(w/'frozen_upstream/completed.json').is_file())
"""))
def collect():
 names=['run.log','launch.json','frozen_upstream/started.json','frozen_upstream/completed.json','frozen_upstream/MSRA_ON.npz','frozen_upstream/MSRA_OFF.npz']
 checks=json.loads(exec_(f"""
from pathlib import Path
import hashlib,json
w=Path({W!r})
print(json.dumps({{n:hashlib.sha256((w/n).read_bytes()).hexdigest() for n in {names!r}}}))
"""))
 for n,h in checks.items():
  p=H/n
  assert not p.exists()
  res=r.transport.request(dict(op='get',remote=W+'/'+n,local=str(p)),timeout=180)
  assert res.get('status')=='downloaded' and fname_sha(p)==h
 with (H/'server_delivery.json').open('x',encoding='utf-8') as f:json.dump(checks,f,indent=2)
if __name__=='__main__':dict(launch=launch,status=status,collect=collect)[sys.argv[1]]()