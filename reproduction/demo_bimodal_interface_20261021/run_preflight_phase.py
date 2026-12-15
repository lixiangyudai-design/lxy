"""Ordinary bounded process launcher; not an agent and no formal training."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
logs = HERE/'logs'
logs.mkdir(exist_ok=True)
(logs/'launcher.pid').write_text(str(os.getpid()), encoding='utf8')
env = dict(os.environ, EI_USE_SDPA='1', PYTHONUNBUFFERED='1', CUDA_VISIBLE_DEVICES='0')
command = [sys.executable, str(HERE/'run_real_preflight.py')]
print(json.dumps({'stage': 'preflight_only', 'command': command}), flush=True)
result = subprocess.run(command, cwd=ROOT, env=env)
(logs/'preflight.exit').write_text(str(result.returncode)+'\n', encoding='utf8')
os.sync()
sys.exit(result.returncode)
