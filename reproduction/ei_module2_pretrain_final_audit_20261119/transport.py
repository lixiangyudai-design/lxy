"""Run the scoped cache and short trial using the existing trusted SSH session."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
source = HERE.parent / "ei_oct_cross_layer_cls_20261119/remote.py"
spec = importlib.util.spec_from_file_location("module2_transport", source)
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
remote.transport.HERE = HERE
remote.transport.BRIDGE = HERE.parent / "ei_oct_native_detail_20261119"
WORK = remote.ROOT + "/reproduction/" + HERE.name + "_run02"
STORE = "/root/" + HERE.name + "_run02_fp32"

FILES = {
    "cache": ("cache.py", "common.py", "trial.py", "b1_pm.py", "模块二_训练配置.yaml"),
    "trial": (),
}


def check():
    return remote.execute(f"""
from pathlib import Path
import shutil, json, subprocess, torch, yaml
w = Path({WORK!r})
print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),bf16=torch.cuda.is_bf16_supported(),
   active_gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                     text=True).strip(),
   cache_disk_free=shutil.disk_usage('/root').free, work_exists=w.exists(),
   store_exists=Path({STORE!r}).exists(),
   stage_one=(w.parent/'ei_module2_oct_patch_retrieval_20261119/runtime_audit/completion.json').is_file())))
""")


def recover_trial():
    return remote.execute(f"""
from pathlib import Path
import json, subprocess
w = Path({WORK!r})
prior = json.loads((w/'trial.launch.json').read_text())
assert not Path('/proc', str(prior['pid'])).exists()
assert not any((w/'results').glob('B[12]*'))
assert not (w/'results/trial_completion.json').exists()
assert (w/'approval_sha256.json').is_file()
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
args = prior['command']
with (w/'trial_recovery.log').open('xb') as log:
    child = subprocess.Popen(args,cwd=str(w),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (w/'trial_recovery.launch.json').open('x') as file:
    json.dump(dict(pid=child.pid, command=args, prior_pid=prior['pid'],
                   reason='container restarted before any short-trial parameter update'),file)
print(child.pid)
""")


def launch(job):
    remote.execute(f"""
from pathlib import Path
import shutil, subprocess
w = Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
if {job!r} == 'cache':
    assert shutil.disk_usage('/root').free > 3 * 1024**3
    assert (w.parent/'ei_module2_oct_patch_retrieval_20261119/runtime_audit/completion.json').is_file()
    Path({STORE!r}).mkdir()
    w.mkdir()
    (w / 'cache_store').symlink_to(Path({STORE!r}),target_is_directory=True)
else:
    assert (w/'results/cache_integrity.json').is_file()
    assert (w/'results/optimizer_probe.json').is_file()
    assert (w/'approval_sha256.json').is_file()
""")
    for name in FILES[job]:
        local = HERE / name
        response = remote.transport.request({"op": "put", "local": str(local), "remote": f"{WORK}/{name}"})
        assert response["status"] == "verified" and response["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    return remote.execute(f"""
from pathlib import Path
import json, subprocess
w = Path({WORK!r})
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
args = [{remote.PYTHON!r}, '-u', str(w / {('cache.py' if job == 'cache' else 'trial.py')!r})]
with (w / {(job + '.log')!r}).open('xb') as log:
    child = subprocess.Popen(args,cwd=str(w),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (w / {(job + '.launch.json')!r}).open('x') as file:
    json.dump(dict(pid=child.pid, command=args),file)
print(child.pid)
""")


def status(job):
    return remote.execute(f"""
from pathlib import Path
import json, subprocess
w = Path({WORK!r})
pid=json.loads((w / {(job + '.launch.json')!r}).read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime='],capture_output=True,text=True).stdout.strip())
print(chr(10).join((w / {(job + '.log')!r}).read_text(errors='replace').splitlines()[-22:]))
""")


def download(job):
    files = [job + ".log"]
    if job == "cache":
        files += ["results/cache_integrity.json", "results/optimizer_probe.json", "results/records_train.json",
                  "results/records_dev.json", "results/data.json"]
    else:
        files += ["trial.launch.json", "trial_recovery.log", "trial_recovery.launch.json",
                  "results/trial_completion.json", "results/trial_metrics.csv", "results/trial_class_metrics.csv",
                  "results/trial_per_record.csv", "results/B1_train.csv", "results/B2_train.csv",
                  "results/B1_first3.json", "results/B2_first3.json",
                  "results/B1_step0049.pt", "results/B2_step0049.pt"]
    listing = remote.execute(f"""
from pathlib import Path
import hashlib,json
w=Path({WORK!r})
print(json.dumps({{k:hashlib.sha256((w/k).read_bytes()).hexdigest() for k in {files!r}}}))
""")
    for name, digest in json.loads(listing).items():
        local = HERE / "server_results" / name
        if not local.exists():
            response = remote.transport.request({"op": "get", "remote": f"{WORK}/{name}", "local": str(local)})
            assert response["status"] == "downloaded"
        assert hashlib.sha256(local.read_bytes()).hexdigest() == digest
    with (HERE / "server_results" / (job + "_SHA256.json")).open("x", encoding="utf-8") as out:
        out.write(listing)
    return listing


def approve_audit():
    names = ("模块二_训练前最终审查.md", "模块二_B1_PM实现与参数核验.md",
             "模块二_特征缓存核验.md", "模块二_训练配置.yaml")
    digest = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}
    file = HERE / "approval_sha256.json"
    with file.open("x", encoding="utf-8") as out:
        json.dump(digest, out, ensure_ascii=False, indent=2)
    response = remote.transport.request({"op": "put", "local": str(file), "remote": f"{WORK}/{file.name}"})
    assert response["status"] == "verified" and response["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    return "Audit deliverables recorded for the authorized short trial; full experiment not authorized."


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        print(check())
    elif action == "recover_trial":
        print(recover_trial())
    elif action == "record_audit":
        print(approve_audit())
    else:
        print({"launch": launch, "status": status, "download": download}[action](sys.argv[2]))
