"""Archive only this finished run locally; verify every downloaded file hash."""
from pathlib import Path
import sys,json,shlex,hashlib,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ei_upstream_excluded_single_chain_20261116'))
from bridge_request import request
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+HERE.name

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    code="""from pathlib import Path
import json,hashlib
p=Path(REMOTE);assert (p/'chain_completed.json').is_file()
files={}
for f in sorted(p.rglob('*')):
 if f.is_file():
  h=hashlib.sha256()
  with f.open('rb') as r:
   for b in iter(lambda:r.read(8*1024*1024),b''):h.update(b)
  files[str(f.relative_to(p))]={'SHA256':h.hexdigest(),'bytes':f.stat().st_size}
print(json.dumps(files))
""".replace('REMOTE',repr(REMOTE))
    response=request(dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(code),timeout=120),60)
    assert response.get('exit_code')==0,response
    manifest=json.loads(response['stdout'])
    target=HERE/'verified_download';target.mkdir(exist_ok=True)
    (HERE/'server_completed_file_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    # Download small scientific outputs before large weight backups.
    for rel,item in sorted(manifest.items(),key=lambda kv:(kv[0].startswith('checkpoints/'),kv[0])):
        local=target/rel
        if local.exists():assert sha(local)==item['SHA256'];continue
        response=request(dict(op='get',remote=REMOTE+'/'+rel,local=str(local.resolve())),wait_seconds=1200)
        assert response.get('status')=='downloaded',response
        assert sha(local)==item['SHA256'],rel
        print(json.dumps(dict(file=rel,bytes=item['bytes'],SHA256_verified=True)),flush=True)
    with (HERE/'archive_download_verified.json').open('x',encoding='utf-8') as f:
        json.dump(dict(state='ALL_NEW_RUN_FILES_ARCHIVED_VERIFIED',files=len(manifest),bytes=sum(v['bytes'] for v in manifest.values()),time_unix=time.time()),f,indent=2)

if __name__=='__main__':main()
