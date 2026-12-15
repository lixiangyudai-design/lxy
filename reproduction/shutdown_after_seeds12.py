"""Wait for the authorized seeds12 pipeline, save results, then stop AutoDL.

Runs independently of SSH. No model, optimizer, or dataset changes are made.
--check-only prints the current plan without writing files or shutting down.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE=TASK/'code'
LOGS=TASK/'logs'
EXPECTED_COMMAND=str(CODE/'reproduction/run_server_seeds12.sh')
SHUTDOWN=Path('/usr/bin/shutdown')
EXPECTED_SHUTDOWN_SHA256='0358e83eeeaf542aa98f64ba9e339c91df46f1e025892d52dba159f4fb1cf027'
PYTHON=TASK/'venv/bin/python'
STATUS=LOGS/'shutdown_after_seeds12.status.json'

def now():return datetime.now().astimezone().isoformat()

def write_status(data):
    data['updated_at']=now()
    temporary=STATUS.with_suffix('.json.partial')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(STATUS)
    print(json.dumps(data),flush=True)

def pipeline_running(pid):
    process=Path(f'/proc/{pid}/cmdline')
    try:return EXPECTED_COMMAND.encode() in process.read_bytes().split(b'\0')
    except FileNotFoundError:return False

def shutdown_hash_ok():
    return SHUTDOWN.is_file() and hashlib.sha256(SHUTDOWN.read_bytes()).hexdigest()==EXPECTED_SHUTDOWN_SHA256

def save_bundle():
    selected=set()
    for pattern in ['seed*.log','seed*.exit','seed*.pid','*source*hash*.txt','launcher_hashes.txt','latest_training_status.json','shutdown_after_seeds12.status.json']:
        selected.update(LOGS.glob(pattern))
    for pattern in ['**/log.csv','**/eval_results.csv','**/results.csv']:
        selected.update((TASK/'out').glob(pattern))
    selected.update((CODE/'runtime_configs').glob('*.json'))
    selected.update((CODE/'reproduction/completed').glob('*.json'))
    for name in ['three_seed_results.json','settings.json','environment_local.json','active_pipeline.json']:
        path=CODE/'reproduction'/name
        if path.is_file():selected.add(path)
    manifest={'created_at':now(),'raw_images_included':False,'model_weights_included':False,
              'checkpoint_locations_and_sizes':[{'path':str(p),'bytes':p.stat().st_size} for p in sorted((TASK/'out').glob('**/best_model.pkl'))]}
    bundle=LOGS/'results_before_shutdown.zip'
    temporary=bundle.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(selected):
            if path.is_file():archive.write(path,path.relative_to(TASK))
        archive.writestr('checkpoint_manifest.json',json.dumps(manifest,indent=2)+'\n')
    temporary.replace(bundle)
    return {'path':str(bundle),'bytes':bundle.stat().st_size,'sha256':hashlib.sha256(bundle.read_bytes()).hexdigest()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    cancellation=LOGS/'AUTO_SHUTDOWN_DISABLED'
    if cancellation.exists():
        print('Automatic shutdown disabled by the latest user instruction',flush=True)
        return
    pid=int((LOGS/'seeds12.pid').read_text().strip())
    state={'state':'waiting_for_experiment','experiment_pid':pid,'pipeline_running':pipeline_running(pid),
           'shutdown_command':str(SHUTDOWN),'shutdown_hash_verified':shutdown_hash_ok(),
           'policy':'Wait for seeds12 exit, snapshot results and logs, sync files, then platform shutdown even on training failure',
           'armed_at':now()}
    if args.check_only:
        print(json.dumps(state,indent=2));return
    if not state['shutdown_hash_verified']:raise RuntimeError('Platform shutdown command identity changed')
    (LOGS/'shutdown_after_seeds12.lock').mkdir()
    (LOGS/'shutdown_after_seeds12.pid').write_text(str(os.getpid())+'\n')
    write_status(state)
    while pipeline_running(pid):
        if cancellation.exists():
            state.update(state='cancelled_by_user',auto_shutdown_enabled=False)
            write_status(state)
            return
        time.sleep(10)
    if cancellation.exists():
        state.update(state='cancelled_by_user',auto_shutdown_enabled=False)
        write_status(state)
        return
    state.update(state='saving_results',pipeline_running=False,experiment_finished_observed_at=now())
    exit_file=LOGS/'seeds12.exit'
    state['experiment_exit_code']=int(exit_file.read_text()) if exit_file.exists() else None
    write_status(state)
    errors=[]
    try:
        snapshot=subprocess.run([str(PYTHON),str(CODE/'reproduction/server_status.py')],capture_output=True,text=True,timeout=60)
        if snapshot.returncode:raise RuntimeError(snapshot.stderr)
        (LOGS/'final_training_status.json').write_text(snapshot.stdout)
        summary=CODE/'reproduction/three_seed_results.json'
        state['three_seed_summary_saved']=summary.is_file() and json.loads(summary.read_text()).get('n_runs')==3
    except Exception as exc:errors.append('snapshot: '+str(exc))
    try:state['result_bundle']=save_bundle()
    except Exception as exc:errors.append('bundle: '+str(exc))
    state.update(state='invoking_platform_shutdown',preservation_errors=errors,shutdown_requested_at=now())
    write_status(state)
    os.sync()
    if cancellation.exists():
        state.update(state='cancelled_by_user',auto_shutdown_enabled=False)
        write_status(state)
        return
    if not shutdown_hash_ok():raise RuntimeError('Platform shutdown command identity changed; refusing unknown executable')
    # This is the platform-provided command documented by AutoDL, not systemctl.
    result=subprocess.run(['/bin/bash',str(SHUTDOWN)])
    state.update(state='shutdown_command_returned',shutdown_returncode=result.returncode)
    write_status(state)
    os.sync()

if __name__=='__main__':main()
