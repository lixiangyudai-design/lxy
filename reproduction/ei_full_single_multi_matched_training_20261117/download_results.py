"""Download only this completed fixed run, checking every file hash."""
from pathlib import Path
import sys,json,shlex,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116'))
from bridge_request import request
remote='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+HERE.name
code='''from pathlib import Path
import hashlib,json
h=Path(DIR)
assert (h/'job_completed.json').exists(),'Run not complete: do not create a result snapshot'
assert not list(h.glob('FAILED*.json')),'Failure receipt exists'
result={}
for p in sorted(h.rglob('*')):
 if not p.is_file():continue
 z=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):z.update(b)
 result[str(p.relative_to(h))]=dict(SHA256=z.hexdigest(),bytes=p.stat().st_size)
print(json.dumps(result))
'''.replace('DIR',repr(remote))
r=request(dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(code),timeout=40),50)
assert r['exit_code']==0,r
manifest=json.loads(r['stdout']);dest=HERE/'verified_download';dest.mkdir(exist_ok=False)
receipts=[]
for name,item in manifest.items():
 target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
 r=request(dict(op='get',remote=remote+'/'+name,local=str(target)),60);assert r.get('status')=='downloaded',r
 assert hashlib.sha256(target.read_bytes()).hexdigest()==item['SHA256'],name
 receipts.append(r)
with (HERE/'remote_output_manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
with (HERE/'download_receipts.json').open('x',encoding='utf-8') as f:json.dump(receipts,f,indent=2)
print(json.dumps(dict(downloaded_files=len(manifest),all_SHA256_pass=True)))
