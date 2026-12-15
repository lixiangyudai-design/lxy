"""Single bounded seed0 screen, no automatic retry or shutdown."""
import json
import os
from pathlib import Path
import subprocess

TASK = Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE = TASK / 'code'
OUT = CODE / 'reproduction/innovation_seed0_prompt_gate_bounded_20261019'
LOG = TASK / 'logs/prompt_gate_bounded_seed0_screen_20261019'

if __name__ == '__main__':
    pre = json.loads((OUT / 'preflight/passed.json').read_text())
    assert pre['state'] == 'passed' and pre['final']['accuracy'] == 1.
    assert not (OUT / 'screen').exists(), 'No automatic retry'
    with LOG.with_suffix('.pid').open('x') as f:
        f.write(str(os.getpid()) + '\n')
    env = dict(os.environ, EI_USE_SDPA='1', ACCELERATE_MIXED_PRECISION='bf16')
    with LOG.with_suffix('.log').open('x') as f:
        result = subprocess.run([str(TASK / 'venv/bin/python'), '-u',
                                 str(CODE / 'reproduction/prompt_gate_bounded_seed0_20261019.py'), 'train'],
                                cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT)
    with LOG.with_suffix('.exit').open('x') as f:
        f.write(str(result.returncode) + '\n')
    os.sync()
    raise SystemExit(result.returncode)
