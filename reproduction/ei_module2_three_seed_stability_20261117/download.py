from pathlib import Path
import sys,json,shlex
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path.insert(0,str(P.parent/'ei_upstream_excluded_single_chain_20261116'))
from bridge_request import request
remote='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'
code='from pathlib import Path; p=Path('+repr(remote+P.name)+'); assert (p/"completed.json").is_file() and not (p/"FAILED.json").exists(); print("ALL_FIXED_RUNS_COMPLETE")'
r=request(dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(code),timeout=20),30);assert r['exit_code']==0,r
def fetch(local,folder,n):
    assert not (local/n).exists(),str(local/n)
    r=request(dict(op='get',remote=remote+folder+'/'+n,local=str(local/n)),50);assert r['status']=='downloaded',r
for n in ['completed.json','started.json','seed1_done.json','seed2_done.json','controller.log']:fetch(P,P.name,n)
for seed in [1,2]:
    name=f'ei_module2_readout_seed{seed}_20261117';local=ROOT/'reproduction'/name
    for n in ['job_completed.json','job_started.json','extract_completed.json','training_completed.json','production_replay_completed.json','step0_readout_equivalence.json','training_first_batch_equivalence.json','paired_training_features.npz','paired_batch_trace.json','initial_readouts.pt']:
        fetch(local,name,n)
    for arm in ['S_SINGLE_READOUT','M_MEAN_READOUT']:
        for n in ['heldout_step0200.npz','readouts_step0200.pt','training_loss.csv','completed.json']:fetch(local,name,arm+'/'+n)
    print('DOWNLOADED_SEED',seed,flush=True)
