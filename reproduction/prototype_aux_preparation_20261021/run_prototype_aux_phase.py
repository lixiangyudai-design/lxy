"""Exclusive serial experiment launcher; no retries, Test or platform actions."""
import json,os,subprocess,sys
from pathlib import Path
TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE=TASK/'code';OUT=CODE/'reproduction/prototype_aux_repair_20261021'
if __name__=='__main__':
    phase=sys.argv[1];assert phase in ['initialize','preflight','paired']
    phases=['control','prototype','compare'] if phase=='paired' else [phase]
    assert all(not (OUT/p).exists() for p in phases),'Existing phase; no automatic retry'
    if phase=='paired':
        assert json.loads((OUT/'formal_launch_review.json').read_text())['state']=='passed'
    log=TASK/('logs/prototype_aux_'+phase+'_20261021')
    with log.with_suffix('.pid').open('x') as f:f.write(str(os.getpid())+'\n')
    env=dict(os.environ,EI_USE_SDPA='1',ACCELERATE_MIXED_PRECISION='bf16')
    with log.with_suffix('.log').open('x') as f:
        for p in phases:
            print(json.dumps({'starting_phase':p}),file=f,flush=True)
            result=subprocess.run([str(TASK/'venv/bin/python'),'-u',str(CODE/'reproduction/prototype_aux_screen_20261021.py'),p],cwd=CODE,env=env,stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:break
    with log.with_suffix('.exit').open('x') as f:f.write(str(result.returncode)+'\n')
    os.sync();raise SystemExit(result.returncode)
