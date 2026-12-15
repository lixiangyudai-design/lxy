"""Sync this task's small audit artifacts exclusively inside its new directory."""
from pathlib import Path
import json,hashlib,tarfile,sys,os
from datetime import datetime
P=Path(__file__).resolve().parent
assert P.name=='demo_patient_independence_followup_20261023' and str(P).startswith('/root/autodl-tmp/')
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
archive=P/'audit_delivery.tar.gz';assert h(archive)==sys.argv[1]
existing=json.loads((P/'server_audit.json').read_text(encoding='utf8'))
source_checks=[]
for path,expected in existing['read_SHA_manifest'].items():
    actual=h(path);assert actual==expected,path
    source_checks.append({'path':path,'sha256':actual,'unchanged':True})
with tarfile.open(archive) as t:
    members=t.getmembers()
    assert all(m.isfile() and Path(m.name).name==m.name and m.name not in ['delivery_receipt.json','audit_delivery.tar.gz'] for m in members)
    for m in members:
        data=t.extractfile(m).read();target=P/m.name
        if target.exists():assert target.read_bytes()==data,m.name
        else:
            with target.open('xb') as f:f.write(data)
manifest=json.loads((P/'delivery_manifest.json').read_text(encoding='utf8'))
for x in manifest['files']:assert h(P/x['name'])==x['sha256'],x['name']
os.sync()
receipt=dict(time=datetime.now().astimezone().isoformat(),state='synced_source_rechecked_stopped',
    source_checks=source_checks,verified_delivery_files=len(manifest['files']),manifest_sha256=h(P/'delivery_manifest.json'),
    archive_sha256=h(archive),new_training=False,model_inference=False,Test_assets_accessed=False,
    server_shutdown_or_restart_requested=False,next_action='wait_for_provider_mapping_and_user_instruction')
with (P/'delivery_receipt.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
os.sync()
print(json.dumps({'state':receipt['state'],'verified_files':receipt['verified_delivery_files'],'receipt_sha256':h(P/'delivery_receipt.json')},ensure_ascii=False))
