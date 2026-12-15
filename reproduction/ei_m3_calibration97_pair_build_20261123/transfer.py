"""Use the authenticated bridge to operate only this isolated run."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ei_module2_pretrain_final_audit_20261119'))
from transport import remote

remote.transport.HERE = HERE
remote.transport.BRIDGE = HERE.parent / 'ei_legacy_three_module_topcon_external_20261123'
WORK = remote.ROOT + '/reproduction/' + HERE.name


def prepare():
    remote.execute(f"from pathlib import Path; Path({WORK!r}).mkdir()")
    for name in ['protocol.json', 'run_backbone.py', 'fit_candidate.py', 'launch_gpu.py']:
        path = HERE/name
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        reply = remote.transport.request(dict(op='put',local=str(path),remote=WORK+'/'+name))
        assert reply['status']=='verified' and reply['sha256']==expected, reply
    print(remote.execute(f"from runpy import run_path; run_path({(WORK+'/launch_gpu.py')!r},run_name='__main__')"))


def status():
    print(remote.execute(f"""
from pathlib import Path
import json, subprocess
work = Path({WORK!r})
pid = json.loads((work/'launch.json').read_text())['pid']
print(subprocess.run(['ps','-p',str(pid),'-o','stat=,etime=,args='],capture_output=True,text=True).stdout)
print(chr(10).join((work/'run.log').read_text(errors='replace').splitlines()[-14:]))
print([p.name for p in work.iterdir() if p.suffix in ('.json','.npz')])
"""))


def retrieve():
    listing = remote.execute(f"""
from pathlib import Path
import json, hashlib
work = Path({WORK!r})
names = ['run.log','launch.json','precheck.json','training_loss.csv','training_completed.json',
         'msra_adapter_step0147.pt','backbone_completed.json','failure.json','fit390.npz','calibration97.npz',
         'candidate_fit_receipt.json','candidate_failure.json','coverage.json','per_class_coverage.csv','calibration_pairs.csv',
         'calibration_pairs.npz','candidate/anchor/terminal.pt','candidate/anchor/receipt.json','candidate/anchor/trace.csv',
         'candidate/RAW/terminal.pt','candidate/RAW/receipt.json','candidate/RAW/trace.csv',
         'candidate/fit_scaling.npz']
print(json.dumps({{name:hashlib.sha256((work/name).read_bytes()).hexdigest() for name in names if (work/name).is_file()}}))
""")
    for name, expected in json.loads(listing).items():
        path = HERE/'server_results'/name
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            reply = remote.transport.request(dict(op='get',local=str(path),remote=WORK+'/'+name))
            assert reply['status']=='downloaded', reply
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    (HERE/'server_results'/'sha256.json').write_text(listing,encoding='utf8')
    print(listing)


if __name__=='__main__':
    {'prepare':prepare,'status':status,'retrieve':retrieve}[sys.argv[1]]()

