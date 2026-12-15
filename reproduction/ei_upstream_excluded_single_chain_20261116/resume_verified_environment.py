"""Environment-only recovery of an import failure before any model/update.

Preserve failed launch receipts. Same scripts, data, budgets and one actual chain.
"""
from pathlib import Path
import json,sys,subprocess,os,time,traceback
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VENV=ROOT.parent/'venv/bin/python'

def save(name,data):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)

def main():
    assert Path(sys.executable).absolute()==VENV.absolute(),sys.executable
    assert not (HERE/'stages').exists(),'Any previous model stage prevents this zero-update recovery'
    assert not (HERE/'environment_recovery_started.json').exists(),'Only one environment repair'
    failed=list(HERE.glob('FAILED_CFP_*.json'))
    assert len(failed)==1
    failure=json.loads(failed[0].read_text())
    assert "ModuleNotFoundError: No module named 'cv2'" in failure['traceback']
    sys.path.insert(0,str(ROOT))
    import torch,numpy,cv2,timm,sklearn
    from data import build_dataloader
    from nets import build_model
    from reproduction.smsa_patch_adapter import attach_smsa_adapters
    from run_locked_chain import verify_sources
    verify_sources()
    save('environment_recovery_started.json',dict(state='ENVIRONMENT_REPAIR_NO_PRIOR_UPDATES',time_unix=time.time(),pid=os.getpid(),
        executable=sys.executable,torch=torch.__version__,numpy=numpy.__version__,cv2=cv2.__version__,timm=timm.__version__,
        failure_retained=str(failed[0]),changes='Interpreter only; no dependency install or training protocol change',prior_updates=0))
    begin=time.monotonic()
    for stage in ['CFP','OCT','EI','MSRA']:
        subprocess.run([sys.executable,'-u',str(HERE/'run_disk_bounded_chain.py'),'--stage',stage],check=True,cwd=ROOT,env=os.environ.copy())
    subprocess.run([sys.executable,'-u',str(HERE/'export_and_diagnose.py')],check=True,cwd=ROOT,env=os.environ.copy())
    save('chain_completed.json',dict(state='COMPLETE_STOPPED',seconds=time.monotonic()-begin,no_M3_fit=True,no_Test=True,no_extra_training_run=True,
        zero_update_import_failure_preserved=True))

if __name__=='__main__':
    try:main()
    except Exception:
        save(f'ENVIRONMENT_RECOVERY_FAILED_{time.time_ns()}.json',dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()));raise
