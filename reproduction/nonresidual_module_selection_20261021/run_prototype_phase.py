"""One task-owned ordinary subprocess launcher. No retry or server stop."""
import json
import os
from pathlib import Path
import subprocess
import sys

TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE=TASK/'code'
OUT=CODE/'reproduction/innovation_seed0_prototype_evidence_20261021'

if __name__=='__main__':
    phase=sys.argv[1]
    assert phase in ['preflight','train']
    folder='screen' if phase=='train' else 'preflight'
    assert not (OUT/folder).exists(), 'Existing phase, no retries or continuation'
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert not gpu, 'GPU occupied; do not interfere with existing tasks'
    if phase=='train':
        assert json.loads((OUT/'preflight/passed.json').read_text())['state']=='passed'
        assert json.loads((OUT/'formal_launch_review.json').read_text())['state']=='passed'
    log=TASK/('logs/prototype_evidence_seed0_'+folder+'_20261021')
    with log.with_suffix('.pid').open('x') as f:f.write(str(os.getpid())+'\n')
    env=dict(os.environ,EI_USE_SDPA='1')
    with log.with_suffix('.log').open('x') as f:
        result=subprocess.run([str(TASK/'venv/bin/python'),'-u',
            str(CODE/'reproduction/prototype_screen_20261021.py'),phase],cwd=CODE,env=env,
            stdout=f,stderr=subprocess.STDOUT)
    with log.with_suffix('.exit').open('x') as f:f.write(str(result.returncode)+'\n')
    os.sync()
    raise SystemExit(result.returncode)
