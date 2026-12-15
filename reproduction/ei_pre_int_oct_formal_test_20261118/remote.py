from pathlib import Path
import hashlib
import json
import shlex
import sys

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "ei_fcanet_short_comparison_20261118"))
import request as transport

transport.m.HERE = H
remote_name = H.name + "_run"
R = "/root/" + remote_name
ROOT = "/root/autodl-tmp/ei_reproduction_20261017"
P = ROOT + "/venv/bin/python"
LINK = ROOT + "/code/reproduction/" + remote_name


def call(code):
    result = transport.request({"op": "exec", "command": P + " -c " + shlex.quote(code), "timeout": 20}, timeout=45)
    assert result.get("exit_code") == 0, result
    return result["stdout"]


mode = sys.argv[1]
if mode == "initial_log":
    target = H / "first_launch.log"
    result = transport.request({"op": "get", "remote": "/root/" + H.name + "/run.log", "local": str(target)}, timeout=50)
    assert target.is_file(), result
elif mode == "launch":
    compile((H / "export_test.py").read_bytes(), "export_test.py", "exec")
    call(f"""from pathlib import Path
import subprocess
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
p=Path({R!r})
p.mkdir()
Path({LINK!r}).symlink_to(p,target_is_directory=True)
""")
    for name in ("export_test.py", "protocol.json"):
        result = transport.request({"op": "put", "local": str(H / name), "remote": LINK + "/" + name}, timeout=50)
        assert result["status"] == "verified" and result["sha256"] == hashlib.sha256((H / name).read_bytes()).hexdigest()
    print(call(f"""from pathlib import Path
import subprocess,json
p=Path({R!r})
with (p/'run.log').open('xb') as f:
    child=subprocess.Popen([{P!r},str(p/'export_test.py')],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=str(p))
with (p/'launch.json').open('x') as f:
    json.dump({{'pid':child.pid}},f)
print(child.pid)
""").strip())
elif mode == "status":
    print(call(f"""from pathlib import Path
import subprocess
p=Path({R!r})
print((p/'run.log').read_text()[-2600:])
print(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True))
print('completed', (p/'completion.json').exists())
"""))
elif mode == "collect":
    files = ["completion.json", "formal_test79_scores.npz", "run.log", "launch.json", "started.json"]
    manifest = json.loads(call(f"""from pathlib import Path
import hashlib,json
p=Path({R!r})
print(json.dumps({{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in {files!r} if (p/n).exists()}}))
"""))
    assert set(files) == set(manifest)
    for name, digest in manifest.items():
        target = H / name
        assert not target.exists()
        result = transport.request({"op": "get", "remote": R + "/" + name, "local": str(target)}, timeout=50)
        assert target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest, result
    with (H / "download_SHA256.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest))
