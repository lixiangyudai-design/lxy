import sys,json,tarfile,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
D=Path(sys.argv[1])
old=json.loads((H.parent/'ei_legacy_three_module_topcon_external_20261123/image_manifest.json').read_text(encoding='utf-8-sig'))
new=json.loads((H/'images.json').read_text())
use={n for n in new if n in old and old[n]['SHA256']==new[n]['sha256']}
missing=sorted(set(new)-use)
P=H/'topcon_delta.tar'
with tarfile.open(P,'x') as t:
    for n in missing:
        m=t.gettarinfo(str(D/n),n)
        assert m.isfile() and m.size==new[n]['bytes']
        m.uid=m.gid=m.mtime=0;m.uname=m.gname=''
        with (D/n).open('rb') as f:t.addfile(m,f)
with P.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
with (H/'transfer.json').open('x',encoding='utf-8') as f:
    json.dump(dict(reuse=sorted(use),new=missing,sha256=h,bytes=P.stat().st_size),f)
print(len(use),len(missing),P.stat().st_size)