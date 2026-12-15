"""Package only task-owned small evidence; never include images/model weights."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,hashlib
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1].parent
archive=OUT/'verified_small_delivery.zip'
assert not archive.exists()
paths=[]
for pattern in ['*.py','*.json','*.md','*.txt','*.npz']:
    paths.extend(OUT.glob(pattern))
for sub in ['preflight','screen','verification']:
    folder=OUT/sub
    paths.extend(p for p in folder.glob('*') if p.is_file() and p.suffix in ['.json','.npz','.csv','.md','.txt'])
paths.extend(p for p in OUT.glob('*_bootstrap.log'))
for phase in ['preflight','screen']:
    paths.extend((ROOT/'logs').glob('spatial_uniform_seed0_'+phase+'_20261031.*'))
paths=sorted(set(paths))
assert paths and all(p.suffix not in ['.pkl','.pt','.pth'] and p.stat().st_size<10*1024*1024 for p in paths)
manifest=[]
with ZipFile(archive,'x',compression=ZIP_DEFLATED) as z:
    for p in paths:
        name=p.relative_to(OUT).as_posix() if p.is_relative_to(OUT) else 'logs/'+p.name
        b=p.read_bytes();manifest.append(dict(archive_name=name,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
        z.writestr(name,b)
    references={'MSRA':OUT.parent/'innovation_seed0_smsa_frozen_repair_20261019/screen',
                'Ordinary':OUT.parent/'msra_plain_bottleneck_control_20261030/screen'}
    for label,folder in references.items():
        for p in sorted(folder.glob('validation_step*')):
            if p.suffix not in ['.npz','.json']:continue
            assert p.stat().st_size<1024*1024
            name='references/'+label+'/'+p.name
            b=p.read_bytes();manifest.append(dict(archive_name=name,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
            z.writestr(name,b)
    z.writestr('download_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
receipt=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(manifest),bytes=archive.stat().st_size)
with (OUT/'delivery_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
