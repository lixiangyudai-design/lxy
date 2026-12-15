"""Fetch the two tagged GitHub release artifacts with verified byte ranges."""
import hashlib
import http.client
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from time import time

ROOT = Path(__file__).resolve().parent / 'upstream'
ASSETS = {
    'model_irf_srf_ped': (407187092, 43968358, 'eed250f507f9f07556eeec09a7876d07cb5f8b6f0cbc932779012679b508a266'),
    'model_nsr_rpe_srf': (407187091, 43968486, 'f06d396a0bfad544bb98e76dcd73eabc9a9ceebd5d03f1753a705ba49482c74b'),
}


class StopRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, new_url):
        return None


def signed_location(asset):
    api = ('https://api.github.com/repos/sinan-cakmak/oct-inference/releases/assets/'
           f'{asset}?byte_probe={int(time())}')
    request = urllib.request.Request(api, headers={'Accept': 'application/octet-stream'})
    try:
        with urllib.request.build_opener(StopRedirect()).open(request, timeout=20) as response:
            raise RuntimeError(f'Unexpected GitHub API status {response.status}')
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308) and exc.headers.get('Location'):
            return exc.headers['Location']
        raise RuntimeError(f'GitHub API returned HTTP {exc.code}') from None


def get_part(job):
    name, total, url, start, end = job
    part = ROOT / (f'.{name}.{start}.part')
    desired = end - start + 1
    if not part.exists():
        part.touch()
    for _ in range(5):
        offset = start + part.stat().st_size
        if offset > end:
            break
        request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-{end}'})
        try:
            with urllib.request.urlopen(request, timeout=35) as response, part.open('ab') as output:
                assert response.status == 206 and response.headers['Content-Range'] == f'bytes {offset}-{end}/{total}'
                written = 0
                while data := response.read(65536):
                    output.write(data)
                    written += len(data)
                assert written == end - offset + 1
        except (OSError, http.client.HTTPException):
            continue
    if part.stat().st_size != desired:
        raise RuntimeError(f'Incomplete byte range for {name} at {start}')
    return name, start, part


def main():
    jobs = []
    for name, (asset, size, _) in ASSETS.items():
        url = signed_location(asset)
        size_per_part = 2097152
        jobs.extend((name, size, url, i, min(size, i + size_per_part)-1) for i in range(0, size, size_per_part))
    pending = {name: [] for name in ASSETS}
    with ThreadPoolExecutor(max_workers=24) as pool:
        for i, task in enumerate(as_completed([pool.submit(get_part,job) for job in jobs]), 1):
            name,start,path = task.result()
            pending[name].append((start,path))
            print(f'{i}/{len(jobs)} verified byte ranges',flush=True)
            _, size, expected = ASSETS[name]
            if len(pending[name]) != (size+2097151)//2097152:
                continue
            digest = hashlib.sha256()
            dst = ROOT / f'{name}.verified'
            with dst.open('xb') as out:
                for _, part in sorted(pending[name]):
                    raw = part.read_bytes()
                    out.write(raw)
                    digest.update(raw)
            assert dst.stat().st_size == size and digest.hexdigest() == expected
            print(f'{name} SHA-256 matched release',flush=True)


if __name__ == '__main__':
    main()
