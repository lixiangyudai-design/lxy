from pathlib import Path
import json,subprocess,sys,time
P=Path(__file__).resolve().parent;ROOT=P.parents[1];start=time.monotonic()
def save(n,z):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(z,f,indent=2)
save('started.json',dict(unix=time.time(),seeds=[1,2],seed0_retrained=False))
for seed in [1,2]:
    target=ROOT/f'reproduction/ei_module2_readout_seed{seed}_20261117'
    save(f'seed{seed}_launch.json',dict(seed=seed,unix=time.time(),cap_each_arm=200))
    r=subprocess.run([sys.executable,str(target/'run_once.py')],cwd=str(ROOT))
    if r.returncode:
        save('FAILED.json',dict(seed=seed,exit_code=r.returncode,second_seed_not_retried=True));sys.exit(r.returncode)
    save(f'seed{seed}_done.json',dict(seed=seed,elapsed_seconds=time.monotonic()-start))
save('completed.json',dict(state='COMPLETE_SEEDS1AND2_STOPPED',seconds=time.monotonic()-start,seed0_retrained=False,Test=False,no_more_runs=True))
