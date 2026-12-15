"""Package completed small task artifacts only, excluding original weights/data."""
from pathlib import Path
import hashlib,json,zipfile
OUT=Path(__file__).resolve().parent
assert json.loads((OUT/'verification/summary.json').read_text())['state']=='COMPLETED_AND_VERIFIED_CPU'
manifest=[]
for p in sorted(OUT.rglob('*')):
    if not p.is_file() or '__pycache__' in p.parts or p.suffix in ['.zip','.partial']:continue
    assert p.stat().st_size<5*1024**2,str(p)
    manifest.append(dict(name=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
with (OUT/'download_manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
archive=OUT/'verified_delivery.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for item in manifest:z.write(OUT/item['name'],item['name'])
    z.write(OUT/'download_manifest.json','download_manifest.json')
receipt=dict(archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,files=len(manifest))
with (OUT/'delivery_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
