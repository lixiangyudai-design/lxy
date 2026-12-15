"""Ordinary task-owned subprocess launcher, not an agent."""
import os
from pathlib import Path
import subprocess
import sys
P=Path(__file__).resolve().parent
phase=sys.argv[1]
assert phase in ['prepare','run']
with (P/'logs'/f'{phase}.pid').open('x') as f:f.write(str(os.getpid()))
r=subprocess.run([sys.executable,str(P/'screen.py'),phase],cwd=P.parents[1],
    env=dict(os.environ,EI_USE_SDPA='1',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0'))
with (P/'logs'/f'{phase}.exit').open('x') as f:f.write(str(r.returncode)+'\n')
os.sync();sys.exit(r.returncode)
