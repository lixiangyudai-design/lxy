"""Package portable source; omit images, weights, local paths and run outputs."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'reproduction/ei_code_bundle_20261016.zip'
excluded={'reproduction/settings.json','reproduction/data_integrity.json',
          'reproduction/latest_preflight_cfp.json','reproduction/latest_preflight_oct.json',
          'reproduction/latest_preflight_fusion.json','reproduction/bundle_manifest.json'}
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(ROOT)
        if any(part in {'__pycache__','weights','out','runtime_configs','preflight','ssh_runtime','remote_logs'} for part in rel.parts):continue
        if rel.as_posix()=='reproduction/ssh_bridge.py':continue
        if path.suffix in {'.pyc','.pth','.pt','.pkl','.zip'} or rel.as_posix() in excluded:continue
        archive.write(path,rel)
receipt={'path':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
         'includes':'patched source, official public splits, launcher, reproduction guide',
         'excludes':'raw images, foundation/task weights, local runtime settings, diagnostic checkpoints'}
(ROOT/'reproduction/bundle_manifest.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
