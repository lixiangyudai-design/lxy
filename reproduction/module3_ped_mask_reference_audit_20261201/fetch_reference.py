"""Fetch a fixed eye-disjoint sample of the public AMD-SD data repackaging."""
import hashlib
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REV = '575d389dc7d6825f50e3d51b8e9a02f20c270628'
API = 'https://huggingface.co/api/datasets/yunyundi/c2p-dataset/tree/'
CONTENT = 'https://huggingface.co/datasets/yunyundi/c2p-dataset/resolve/'
PATTERN = re.compile(r'(\d+)_(\d+)[.]png$')


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=20) as r:
                return r.read(), r.headers
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def tree(folder):
    url = f'{API}{REV}/AMDSD/{folder}?recursive=false&limit=1000'
    entries = {}
    while url:
        data, headers = fetch(url)
        for item in json.loads(data):
            name = item['path'].rsplit('/', 1)[-1]
            if item['type'] == 'file' and PATTERN.fullmatch(name):
                assert name not in entries
                entries[name] = item
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', headers.get('Link',''))
        url = nxt.group(1) if nxt else None
        assert url is None or url.startswith(API)
    return entries


def save(record):
    for field in ('image', 'mask'):
        item = record[field]
        data, _ = fetch(f'{CONTENT}{REV}/{item["path"]}')
        assert len(data) == item['size'] and data.startswith(b'\x89PNG\r\n\x1a\n')
        digest = hashlib.sha256(data).hexdigest()
        if 'lfs' in item:
            assert digest == item['lfs']['oid']
        else:
            header = f'blob {len(data)}\0'.encode()
            assert hashlib.sha1(header+data).hexdigest() == item['oid']
        item['local_sha256'] = digest
        path = HERE / 'pairs' / field / record['file']
        path.write_bytes(data)
    return record


def main():
    with ThreadPoolExecutor(max_workers=2) as p:
        images,masks = p.map(tree, ('images','masks_unbinary'))
    groups = defaultdict(list)
    for name in sorted(set(images)&set(masks)):
        assert PATTERN.fullmatch(name)
        eye, slice_number = map(int, PATTERN.fullmatch(name).groups())
        groups[eye].append((slice_number,name))
    assert len(groups)>=36
    sort_key = lambda eye: hashlib.sha256(f'AMD-SD PED audit 20261201:{eye}'.encode()).hexdigest()
    records = []
    for eye in sorted(groups,key=sort_key)[:36]:
        available = sorted(groups[eye])
        scan, name = available[(len(available)-1)//2]
        records.append(dict(eye=eye,slice=scan,file=name,image=images[name],mask=masks[name]))
    for field in ('image','mask'):
        (HERE/'pairs'/field).mkdir(parents=True,exist_ok=True)
    with (HERE/'roster.json').open('x',encoding='utf-8') as f:
        json.dump(dict(revision=REV,source='C2P repackaging of AMD-SD',matched_eye_ids=len(groups),
                       matched_files=sum(map(len,groups.values())),
                       selection='36 SHA256-ranked eye IDs; each lower middle available slice; no use of labels or predictions',
                       files=[r['file'] for r in records]),f,indent=2)
    with ThreadPoolExecutor(max_workers=10) as p:
        records=list(p.map(save,records))
    with (HERE/'reference_manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(revision=REV,records=records),f,indent=2)
    print(f'Fetched {len(records)} verified image and annotation pairs.')


if __name__=='__main__':
    main()
