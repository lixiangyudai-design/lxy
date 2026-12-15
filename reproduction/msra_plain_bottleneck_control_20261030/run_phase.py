"""One exclusive ordinary-bottleneck phase; no retries, continuations, or shutdown actions."""
import json
import os
from pathlib import Path
import subprocess
import sys

TASK = Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE = TASK / 'code'
OUT = CODE / 'reproduction/msra_plain_bottleneck_control_20261030'

if __name__ == '__main__':
    phase = sys.argv[1]
    assert phase in ['preflight', 'train']
    folder = 'screen' if phase == 'train' else 'preflight'
    assert not (OUT / folder).exists(), 'Existing phase; no automatic retry'
    if phase == 'train':
        pre = json.loads((OUT / 'preflight/passed.json').read_text())
        assert pre['state'] == 'passed' and pre['frozen_state_unchanged']
        assert pre['cpu_and_cuda_rng_preserved_on_attach']
    log = TASK / ('logs/plain_bottleneck_seed0_' + folder + '_20261030')
    with log.with_suffix('.pid').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    env = dict(os.environ, EI_USE_SDPA='1', ACCELERATE_MIXED_PRECISION='bf16')
    with log.with_suffix('.log').open('x') as f:
        result = subprocess.run([str(TASK / 'venv/bin/python'), '-u',
                                 str(CODE / 'reproduction/msra_plain_bottleneck_control_20261030/screen_control.py'), phase],
                                cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT)
    with log.with_suffix('.exit').open('x') as f:
        f.write(str(result.returncode) + '\n')
    os.sync()
    raise SystemExit(result.returncode)
