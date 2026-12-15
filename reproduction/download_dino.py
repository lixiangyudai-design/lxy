"""Download the official register ViT-B weights with a resumable partial file."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
URL='https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth'
TARGET=ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth'

def main():
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    partial=TARGET.with_suffix('.pth.partial')
    if not TARGET.exists():
        offset=partial.stat().st_size if partial.exists() else 0
        headers={'Range':f'bytes={offset}-'} if offset else {}
        request=urllib.request.Request(URL,headers=headers)
        with urllib.request.urlopen(request,timeout=60) as response:
            resume=offset and response.status==206
            if not resume:offset=0
            total=int(response.headers.get('Content-Length','0'))+offset
            count=offset;last=time.monotonic();start=last
            with partial.open('ab' if resume else 'wb') as out:
                while chunk:=response.read(1024*1024):
                    out.write(chunk);count+=len(chunk)
                    if time.monotonic()-last>=5:
                        print(json.dumps({'downloaded_MiB':round(count/2**20,1),'total_MiB':round(total/2**20,1),'elapsed_s':round(time.monotonic()-start,1)}),flush=True)
                        last=time.monotonic()
            if total and count!=total:raise RuntimeError(f'Incomplete download: {count}/{total}')
        partial.replace(TARGET)
    digest=hashlib.sha256()
    with TARGET.open('rb') as f:
        while block:=f.read(8*1024*1024):digest.update(block)
    result={'url':URL,'path':str(TARGET),'bytes':TARGET.stat().st_size,'sha256':digest.hexdigest(),
            'note':'SHA256 records local artifact identity; no independently published reference hash was assumed'}
    (ROOT/'reproduction/base_weight.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
