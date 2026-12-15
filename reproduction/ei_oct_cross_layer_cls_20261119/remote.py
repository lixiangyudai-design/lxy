"""Run or retrieve the fixed CUDA experiment through the authenticated bridge."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys

HERE = Path(__file__).resolve().parent
source = HERE.parent / "ei_correction_calibration_protocol_20261118/request.py"
spec = importlib.util.spec_from_file_location("experiment_transport", source)
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)
transport.BRIDGE = transport.HERE = HERE

BASE = "/root/autodl-tmp/ei_reproduction_20261017"
ROOT = BASE + "/code"
CHAIN = ROOT + "/reproduction/ei_correction_calibration_protocol_20261118"
WORK = ROOT + "/reproduction/" + HERE.name
PYTHON = BASE + "/venv/bin/python"


def execute(code):
    req = {"op": "exec", "command": PYTHON + " -c " + shlex.quote(code), "timeout": 40}
    result = transport.request(req, timeout=70)
    if result.get("exit_code") != 0:
        raise RuntimeError(result)
    return result["stdout"].strip()


def launch():
    execute(f"from pathlib import Path; Path({WORK!r}).mkdir()")
    for name in ("protocol.json", "run.py", "compare.py"):
        local = HERE / name
        result = transport.request({"op": "put", "local": str(local), "remote": f"{WORK}/{name}"})
        assert result["status"] == "verified" and result["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    return execute(f"""
from pathlib import Path
import json, subprocess
work = Path({WORK!r})
active = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                 text=True).strip()
assert not active, ('GPU already occupied', active)
image_root = json.loads(Path({(CHAIN + '/runtime_verified.json')!r}).read_text())['image_root']
assert Path(image_root).is_dir()
with (work / 'run.log').open('xb') as log:
    args = [{PYTHON!r}, '-u', str(work/'run.py'), '--image-root', image_root, '--out', str(work/'cuda_run')]
    job = subprocess.Popen(args, cwd=str(work), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
with (work / 'launch.json').open('x') as record:
    json.dump(dict(pid=job.pid, command=args), record)
print(job.pid)
""")


def status():
    return execute(f"""
from pathlib import Path
import json, subprocess
work = Path({WORK!r})
pid = json.loads((work / 'launch.json').read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime=,args='],capture_output=True,text=True).stdout.strip())
print(chr(10).join((work/'run.log').read_text(errors='replace').splitlines()[-23:]))
for file in ('precheck.json','completion.json'):
    item = work / 'cuda_run' / file
    if item.is_file(): print(file, item.read_text())
""")


def download():
    listing = execute(f"""
from pathlib import Path
import json, hashlib
work = Path({WORK!r})
files = ['run.log', 'launch.json', 'cuda_run/precheck.json', 'cuda_run/completion.json',
         'cuda_run/fit390.npz', 'cuda_run/held122.npz', 'cuda_run/metrics.csv',
         'cuda_run/class_metrics.csv', 'cuda_run/per_record.csv', 'cuda_run/optimizer.json',
         'cuda_run/A_FINAL.npz', 'cuda_run/B_CROSS.npz']
print(json.dumps({{name:hashlib.sha256((work/name).read_bytes()).hexdigest()
                  for name in files if (work/name).is_file()}}))
""")
    for name, digest in json.loads(listing).items():
        local = HERE / "server_results" / name
        if local.exists():
            assert hashlib.sha256(local.read_bytes()).hexdigest() == digest
            continue
        result = transport.request({"op": "get", "remote": f"{WORK}/{name}", "local": str(local)})
        assert result["status"] == "downloaded" and hashlib.sha256(local.read_bytes()).hexdigest() == digest
    with (HERE / "server_results/sha256.json").open("x", encoding="utf-8") as file:
        json.dump(json.loads(listing), file, indent=2)
    return listing


def preflight():
    return execute(f"""
from pathlib import Path
import hashlib, json, shutil, subprocess
import numpy, scipy, sklearn, torch
root = Path({ROOT!r})
chain = Path({CHAIN!r})
execution = json.loads((chain/'split_execution.json').read_text())
assert all(len(execution[key]) == n for key,n in (('upstream_ids',390),('development_ids',122)))
paths = [chain/'checkpoints/EI/runs_0/best_model.pkl',
         root/'reproduction/ei_pre_int_oct_holdout122_20261118/fixed_holdout122_scores.npz']
checks = {{}}
for p in paths:
    if p.is_file():
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(8388608),b''): h.update(chunk)
        checks[p.name] = h.hexdigest()
    else: checks[p.name] = None
gpu = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
print(json.dumps(dict(torch=torch.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
      sklearn=sklearn.__version__, cuda=torch.cuda.is_available(), bf16=torch.cuda.is_bf16_supported(),
      gpu=torch.cuda.get_device_name(0), gpu_jobs=gpu, hashes=checks,
      free=shutil.disk_usage(root).free, work_exists=Path({WORK!r}).exists(),
      images=Path(json.loads((chain/'runtime_verified.json').read_text())['image_root']).is_dir())))
""")


if __name__ == "__main__":
    print({"preflight": preflight, "launch": launch, "status": status, "download": download}[sys.argv[1]]())
