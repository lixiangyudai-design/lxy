"""Use the active credential-in-memory bridge for this isolated preflight."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / "ei_oct_native_detail_20261119"
source = HERE.parent / "ei_oct_cross_layer_cls_20261119/remote.py"
spec = importlib.util.spec_from_file_location("experiment_transport", source)
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
remote.transport.BRIDGE = BRIDGE
remote.transport.HERE = HERE
WORK = remote.ROOT + "/reproduction/" + HERE.name

JOBS = {
    "source": ("runtime_probe.py", ("audit_scope.py", "runtime_probe.py")),
    "interface": ("interface_probe.py", ("module2.py", "interface_probe.py")),
}


def launch(job):
    main, files = JOBS[job]
    remote.execute(f"""
from pathlib import Path
import subprocess
w = Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
if {job!r} == 'source':
    w.mkdir()
else:
    assert (w/'runtime_audit/completion.json').is_file()
""")
    for name in files:
        file = HERE / name
        response = remote.transport.request({"op": "put", "local": str(file), "remote": f"{WORK}/{name}"})
        assert response["status"] == "verified" and response["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    return remote.execute(f"""
from pathlib import Path
import json, subprocess
w = Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
with (w/{(job+'.log')!r}).open('xb') as output:
    proc = subprocess.Popen([{remote.PYTHON!r},'-u',str(w/{main!r})],cwd=str(w),
                            stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
with (w/{(job+'.launch.json')!r}).open('x') as out:
    json.dump(dict(pid=proc.pid),out)
print(proc.pid)
""")


def status(job):
    return remote.execute(f"""
from pathlib import Path
import json, subprocess
w = Path({WORK!r})
pid = json.loads((w/{(job+'.launch.json')!r}).read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout.strip())
print(chr(10).join((w/{(job+'.log')!r}).read_text(errors='replace').splitlines()[-18:]))
""")


def download(job):
    files = [job + ".log"]
    if job == "source":
        files += ["runtime_audit/completion.json", "runtime_audit/data_audit.json"]
    else:
        files += ["interface_audit/completion.json"]
    listing = remote.execute(f"""
from pathlib import Path
import hashlib, json
w = Path({WORK!r})
print(json.dumps({{name:hashlib.sha256((w/name).read_bytes()).hexdigest() for name in {files!r}}}))
""")
    for name, digest in json.loads(listing).items():
        local = HERE / "server_results" / name
        assert not local.exists()
        response = remote.transport.request({"op": "get", "remote": f"{WORK}/{name}", "local": str(local)})
        assert response["status"] == "downloaded" and hashlib.sha256(local.read_bytes()).hexdigest() == digest
    with (HERE / "server_results" / (job + "_SHA256.json")).open("x", encoding="utf-8") as out:
        out.write(listing)
    return listing


if __name__ == "__main__":
    print({"launch": launch, "status": status, "download": download}[sys.argv[1]](sys.argv[2]))
