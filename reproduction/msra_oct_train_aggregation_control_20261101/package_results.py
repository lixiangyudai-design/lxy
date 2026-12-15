"""Small artifacts only: no weights, images, old archives or Test."""
from pathlib import Path
import json,hashlib,zipfile
OUT=Path(__file__).resolve().parent
assert json.loads((OUT/'verification/summary.json').read_text())['state']=='COMPLETED_AND_VERIFIED_CPU'
files=[]
for f in sorted(OUT.rglob('*')):
    if not f.is_file() or f.suffix in ['.pt','.pkl','.pth','.zip','.pyc'] or '__pycache__' in f.parts or 'outputs' in f.parts:continue
    assert f.stat().st_size<8*1024**2
    files.append(dict(name=f.relative_to(OUT).as_posix(),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
with (OUT/'download_manifest.json').open('x',encoding='utf-8') as f:json.dump(files,f,ensure_ascii=False,indent=2)
archive=OUT/'verified_delivery.zip'
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    z.write(OUT/'download_manifest.json','download_manifest.json')
    for entry in files:z.write(OUT/entry['name'],entry['name'])
receipt=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,files=len(files),no_checkpoints_downloaded=True)
with (OUT/'delivery_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
