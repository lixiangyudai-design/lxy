from pathlib import Path
import tarfile, json, hashlib,sys
H=Path(__file__).resolve().parent
D=Path(sys.argv[1])
manifest=json.loads((H/'image_manifest.json').read_text(encoding='utf-8-sig'))
A=H/'topcon_locked_images.tar'
assert len(manifest)==634
with tarfile.open(A,'x') as tar:
    for name,meta in sorted(manifest.items()):
        p=D/name
        assert p.stat().st_size==meta['bytes']
        with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==meta['SHA256']
        ti=tar.gettarinfo(str(p),arcname=name)
        assert ti.isfile()
        ti.uid=ti.gid=ti.mtime=0;ti.uname=ti.gname=''
        with p.open('rb') as f:tar.addfile(ti,f)
with tarfile.open(A) as tar:
    assert sorted(m.name for m in tar.getmembers())==sorted(manifest)
with A.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
with (H/'transfer_manifest.json').open('x',encoding='utf-8') as f:json.dump(dict(images=len(manifest),archive_SHA256=digest,bytes=A.stat().st_size),f,indent=2)
print(digest,A.stat().st_size)