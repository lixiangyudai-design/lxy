"""Launch the frozen native-detail screen and retrieve exact outputs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
source = HERE.parent / "ei_oct_cross_layer_cls_20261119/remote.py"
spec = importlib.util.spec_from_file_location("remote_transport", source)
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
remote.transport.BRIDGE = remote.transport.HERE = HERE
remote.WORK = remote.ROOT + "/reproduction/" + HERE.name
WORK = remote.WORK


def launch():
    remote.execute(f"""
from pathlib import Path
import subprocess
work = Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert (work.parent/'ei_oct_cross_layer_cls_20261119/compare.py').is_file()
work.mkdir()
""")
    for name in ("protocol.json", "run.py"):
        local = HERE / name
        result = remote.transport.request({"op": "put", "local": str(local), "remote": f"{WORK}/{name}"})
        assert result["status"] == "verified" and result["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    return remote.execute(f"""
from pathlib import Path
import json, subprocess
work = Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
args = [{remote.PYTHON!r}, '-u', str(work/'run.py')]
with (work/'run.log').open('xb') as log:
    job = subprocess.Popen(args,cwd=str(work),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (work/'launch.json').open('x') as f:
    json.dump(dict(pid=job.pid, command=args), f)
print(job.pid)
""")


def download():
    files = ("launch.json", "run.log", "cuda_run/completion.json", "cuda_run/scores.npz",
             "cuda_run/metrics.csv", "cuda_run/class_metrics.csv", "cuda_run/per_record.csv",
             "cuda_run/window_audit.csv")
    listing = remote.execute(f"""
from pathlib import Path
import hashlib, json
work = Path({WORK!r})
print(json.dumps({{name:hashlib.sha256((work/name).read_bytes()).hexdigest() for name in {files!r}}}))
""")
    for name, digest in json.loads(listing).items():
        local = HERE / "server_results" / name
        assert not local.exists()
        result = remote.transport.request({"op": "get", "remote": f"{WORK}/{name}", "local": str(local)})
        assert result["status"] == "downloaded" and hashlib.sha256(local.read_bytes()).hexdigest() == digest
    with (HERE / "server_results/sha256.json").open("x", encoding="utf-8") as file:
        file.write(listing)
    return listing


if __name__ == "__main__":
    command = {"preflight": remote.preflight, "launch": launch, "status": remote.status, "download": download}
    print(command[sys.argv[1]]())
