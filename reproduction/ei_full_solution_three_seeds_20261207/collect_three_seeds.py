"""Collect both verified remote exports, then run the frozen local evaluator once."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

HERE=Path(__file__).resolve().parent
QUEUE=HERE.parent/'ei_four_method_benchmark_20261208'/'server_requests'
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/full_solution_three_seeds_20261208'
COLLECT=HERE/'collected_run1'
OUTPUT=HERE/'results_run1'
FILES=('development79.npz','formal_test79.npz','trained_selector.npz','export_completed.json')


def request(code,downloads=None):
    req=QUEUE/f'three_seed_{uuid4().hex}.request.json'
    controls=dict(python=code)
    if downloads:
        controls['downloads']=downloads
    temporary=req.with_suffix('.pending')
    temporary.write_text(json.dumps(controls),encoding='utf-8')
    temporary.rename(req)
    reply=req.with_suffix('.response.json')
    for _ in range(60):
        if reply.is_file():
            try:
                answer=json.loads(reply.read_text(encoding='utf-8-sig'))
            except json.JSONDecodeError:
                time.sleep(1)
                continue
            if not answer['ok']:
                raise RuntimeError(answer['error'])
            return answer['data']
        time.sleep(1)
    raise TimeoutError('Remote authentication bridge did not respond to the queued request')


def wait_export():
    stage=os.environ.get('EI_THREE_SEED_EXPORT_PHASE','export')
    code='''from pathlib import Path
import json
p=Path({remote!r})
print(json.dumps({{stage:(p/(stage+'.exit')).read_text().strip() if (p/(stage+'.exit')).is_file() else None for stage in ('train',{stage!r})}}))
'''.format(remote=REMOTE,stage=stage)
    last=None
    for _ in range(240):
        result=request(code)
        result['export']=result.pop(stage)
        if result!=last:
            print(result,flush=True)
            last=result
        if result['train'] not in (None,'0') or result['export'] not in (None,'0'):
            raise RuntimeError(f'Remote stage failed: {result}')
        if result==dict(train='0',export='0'):
            return
        time.sleep(30)
    raise TimeoutError('Remote export timed out')


def collect():
    bridge_dir=QUEUE.parent
    downloads=[]
    for seed in (1,2):
        root=COLLECT/f'seed{seed}'
        root.mkdir(parents=True,exist_ok=True)
        for name in FILES:
            downloads.append(dict(source=f'{REMOTE}/seed{seed}_run1/{name}',destination=os.path.relpath(root/name,bridge_dir)))
    result=request('import json;print(json.dumps(dict(download=True)))',downloads)
    assert result['download']
    for seed in (1,2):
        root=COLLECT/f'seed{seed}'
        hashes=json.loads((root/'export_completed.json').read_text())
        for name in FILES[:-1]:
            with (root/name).open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==hashes[name],(seed,name)
    return dict(remote=REMOTE,validated_seed_exports=[1,2])


if __name__=='__main__':
    wait_export()
    print(collect(),flush=True)
    rc=subprocess.run([sys.executable,'-B','-u',str(HERE/'score_three_seeds.py'),str(COLLECT),str(OUTPUT)],cwd=HERE,check=False)
    (HERE/'local_final_score.exit').write_text(str(rc.returncode),encoding='ascii')
    sys.exit(rc.returncode)
