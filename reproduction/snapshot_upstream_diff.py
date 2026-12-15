"""Record modifications against the preserved official source snapshot."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--snapshot',required=True,type=Path)
args=p.parse_args()
changed=[];diffs=[];hashes={}
for old in sorted(args.snapshot.rglob('*')):
    if not old.is_file():continue
    rel=old.relative_to(args.snapshot)
    if '__pycache__' in rel.parts or old.suffix=='.pyc':continue
    new=ROOT/rel
    if not new.is_file():raise FileNotFoundError(new)
    a=old.read_bytes();b=new.read_bytes()
    if a==b:continue
    # Cross-platform newline differences alone are not semantic source changes.
    before=a.decode('utf-8').splitlines(True);after=b.decode('utf-8').splitlines(True)
    before=[s.rstrip('\r\n')+'\n' for s in before]
    after=[s.rstrip('\r\n')+'\n' for s in after]
    if before==after:continue
    name=rel.as_posix();changed.append(name)
    hashes[name]={'upstream_sha256':hashlib.sha256(a).hexdigest(),'local_sha256':hashlib.sha256(b).hexdigest()}
    diffs.extend(difflib.unified_diff(before,after,fromfile='upstream/'+name,tofile='reproduction/'+name))
(ROOT/'reproduction/upstream_changes.patch').write_text(''.join(diffs),encoding='utf-8')
(ROOT/'reproduction/changed_upstream_files.json').write_text(json.dumps(changed,indent=2)+'\n',encoding='utf-8')
(ROOT/'reproduction/changed_source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'changed_files':changed,'count':len(changed)}))
