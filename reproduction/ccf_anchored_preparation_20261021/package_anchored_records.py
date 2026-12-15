"""Package only small new-task records, sources and residual deltas after audit."""
from pathlib import Path
import hashlib
import json
import os
import tarfile

TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE=TASK/'code'
OUT=CODE/'reproduction/innovation_seed0_ccf_anchored_repair_20261021'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

if __name__=='__main__':
    audit=json.loads((OUT/'server_completion_audit.json').read_text())
    review=json.loads((OUT/'completion_review.json').read_text())
    assert audit['state']=='verified' and review['state']=='passed'
    paths={}
    allowed={'.py','.json','.jsonl','.npz','.log','.exit','.pid','.csv','.md'}
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.suffix in allowed and '__pycache__' not in p.parts:
            assert not p.is_symlink() and p.stat().st_size<3*1024*1024
            paths[p]=p.relative_to(OUT).as_posix()
    for p in [Path(audit['delta_checkpoint_checks'][k]['path']) for k in ['best','final']]:
        assert p.is_relative_to(OUT) and p.stat().st_size<2*1024*1024
        paths[p]=p.relative_to(OUT).as_posix()
    for name in ['ccf_residual_20261021.py','ccf_anchored_seed0_20261021.py','ccf_anchored_repair_20261021.py','smsa_patch_adapter.py']:
        p=CODE/'reproduction'/name;paths[p]='sources/'+name
    for phase in ['preflight','screen']:
        for ext in ['pid','exit','log']:
            p=TASK/f'logs/ccf_anchored_seed0_{phase}_20261021.{ext}';paths[p]='pipeline_logs/'+p.name
    assert sum(p.stat().st_size for p in paths)<15*1024*1024
    manifest=[{'path':name,'bytes':p.stat().st_size,'sha256':sha(p)} for p,name in paths.items()]
    mp=OUT/'small_records_manifest.json'
    with mp.open('x') as f:json.dump(manifest,f,indent=2)
    paths[mp]=mp.name
    bundle=OUT/'verified_small_records.tar.gz'
    with tarfile.open(bundle,'x:gz') as tar:
        for p,name in paths.items():tar.add(p,arcname=name,recursive=False)
    receipt={'bundle':str(bundle),'bytes':bundle.stat().st_size,'sha256':sha(bundle),
             'files':len(paths),'large_base_checkpoint_included':False,'raw_images_included':False}
    with (OUT/'small_records_bundle_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
    os.sync();print(json.dumps(receipt))
