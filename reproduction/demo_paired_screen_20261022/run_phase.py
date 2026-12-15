"""Ordinary phase subprocess launcher, not an agent."""
import os
from pathlib import Path
import subprocess
import sys

P = Path(__file__).resolve().parent
phase = sys.argv[1]
assert phase in ['prepare', 'run']
(P/'logs'/f'{phase}.pid').write_text(str(os.getpid()))
env = dict(os.environ, EI_USE_SDPA='1', PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES='0')
result = subprocess.run([sys.executable, str(P/'screen.py'), phase], cwd=P.parents[1], env=env)
(P/'logs'/f'{phase}.exit').write_text(str(result.returncode)+'\n')
os.sync()
sys.exit(result.returncode)
