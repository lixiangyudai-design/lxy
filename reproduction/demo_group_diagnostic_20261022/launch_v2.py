"""Ordinary one-shot diagnostic subprocess launcher; never starts training."""
import os
from pathlib import Path
import subprocess
import sys
TASK=Path(__file__).resolve().parent;P=TASK/'attempt2'
with (P/'diagnostic.pid').open('x') as f:f.write(str(os.getpid()))
r=subprocess.run([sys.executable,str(TASK/'run_diagnostic_v2.py')],cwd=TASK.parents[1],
    env=dict(os.environ,EI_USE_SDPA='1',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0'))
with (P/'diagnostic.exit').open('x') as f:f.write(str(r.returncode)+'\n')
os.sync();sys.exit(r.returncode)
