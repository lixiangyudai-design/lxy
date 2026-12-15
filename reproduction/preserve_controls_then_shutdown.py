"""Preserve completed task artifacts; stop this instance only after local SHA acknowledgement."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tarfile
import time
import traceback

TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE=TASK/'code'
CONTROL=CODE/'reproduction/protocol_controls_20261018'
BACKUP=TASK/'preserved_controls_20261018'
STATUS=TASK/'logs/preserve_controls_shutdown.status.json'
POLICY=CODE/'reproduction/server_policy.json'
SHUTDOWN_SHA='0358e83eeeaf542aa98f64ba9e339c91df46f1e025892d52dba159f4fb1cf027'

def now():return datetime.now().astimezone().isoformat()
def read(p):return json.loads(p.read_text())
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def state(name,**kw):
    previous=read(STATUS) if STATUS.exists() else {}
    previous.update(state=name,updated_at=now(),**kw);save(STATUS,previous)
    print(json.dumps(previous),flush=True)
def authorized():
    policy=read(POLICY)
    return policy.get('shutdown_after_controls_and_verified_backup') is True
def pipeline_running():
    pid=int((TASK/'logs/protocol_controls_20261018.pid').read_text())
    proc=Path(f'/proc/{pid}')
    if not proc.exists():return False
    if 'State:\tZ' in (proc/'status').read_text():return False
    return b'reproduction/run_protocol_controls.sh' in (proc/'cmdline').read_bytes()
def require(condition,message):
    if not condition:raise RuntimeError(message)

def validate_completion():
    require(int((TASK/'logs/protocol_controls_20261018.exit').read_text())==0,'Training did not exit successfully')
    expected={(a,s,n) for a,ss in [('historical_cyclic_nll',['cfp','oct','fusion']),('cosine_legacy_gate_ce',['fusion'])] for s in ss for n in range(3)}
    receipts=[read(p) for p in (CONTROL/'completed').rglob('*.json')]
    require({(d['arm'],d['stage'],d['seed']) for d in receipts}==expected and len(receipts)==12,'Expected twelve completed control stages')
    baseline=[read(CODE/f'reproduction/completed/{s}_run{n}.json') for s in ['cfp','oct','fusion'] for n in range(3)]
    for d in receipts+baseline:
        cp=Path(d['checkpoint']);require(cp.is_file(),'Missing checkpoint '+str(cp))
        if d.get('checkpoint_sha256'):require(sha(cp)==d['checkpoint_sha256'],'Checkpoint hash mismatch '+str(cp))
        if d.get('config_sha256'):require(sha(Path(d['config']))==d['config_sha256'],'Config hash mismatch')
        for rel,value in d.get('source_sha256',{}).items():require(sha(CODE/rel)==value,'Source changed '+rel)
        for parent in d.get('same_seed_mor_source',[]):require(sha(Path(parent['path']))==parent['sha256'],'Initialization hash mismatch')
    plan=read(CONTROL/'design_manifest.json')
    for item in plan['baseline_configs'].values():require(sha(Path(item['path']))==item['sha256'],'Baseline config changed')
    summary=read(CONTROL/'validation_comparison.json')
    require(len(summary['arms'])==3 and all(len(d['values'])==3 for d in summary['arms'].values()),'Incomplete validation comparison')
    require(summary['test_set_used_for_controls'] is False,'Unexpected test use')
    histories=list((TASK/'protocol_controls_20261018/outputs').rglob('protocol_validation_history.jsonl'))
    require(len(histories)==12,'Missing effective schedule histories')
    for p in histories:
        first=json.loads(p.read_text().splitlines()[0]);cyclic='historical_cyclic_nll' in str(p)
        require(abs(first['momentum']-(.9 if cyclic else .95))<1e-10,'Unexpected effective momentum')
        require(abs(first['lr_next_step']-(1e-5 if cyclic else 0))<1e-12,'Unexpected initial LR')
    audit={'verified_at':now(),'control_stages':12,'baseline_stages':9,'checkpoint_count':21,'config_source_initialization_hashes_verified':True,'effective_schedule_histories_verified':12,'validation_only':True,'summary':summary}
    save(BACKUP/'completion_audit.json',audit)

def preserve():
    BACKUP.mkdir(parents=True,exist_ok=True)
    validate_completion()
    selected=[]
    for root in [CODE,TASK/'data',TASK/'out',TASK/'protocol_controls_20261018/outputs']:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and '.git' not in p.parts and not p.name.endswith('.partial'):
                selected.append(p)
    for p in sorted((TASK/'logs').glob('*')):
        if p.is_file() and p.name.startswith(('seed','protocol_controls_')):selected.append(p)
    selected.append(BACKUP/'completion_audit.json')
    selected=sorted(set(selected))
    require(all(p.resolve().is_relative_to(TASK.resolve()) for p in selected),'Archive path outside task')
    total=sum(p.stat().st_size for p in selected)
    require(shutil.disk_usage(BACKUP).free>total+2*1024**3,'Insufficient server disk for full backup')
    sources={}
    for p in selected:
        rel=str(p.relative_to(TASK));source=p
        if p.stat().st_size<16*1024**2:
            source=BACKUP/'frozen_small_files'/rel
            source.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,source)
        sources[rel]=source
    state('hashing_completed_artifacts',file_count=len(selected),source_bytes=total)
    manifest={'created_at':now(),'task_root':str(TASK),'coverage':'Full code and foundation weight, all task data images, baseline and control models and outputs, training logs; no venv duplication','files':[{'path':rel,'bytes':source.stat().st_size,'sha256':sha(source)} for rel,source in sources.items()]}
    save(BACKUP/'archive_manifest.json',manifest)
    archive=BACKUP/'EI_full_preservation_20261018.tar'
    require(not archive.exists(),'Refusing to overwrite preservation archive')
    temporary=archive.with_suffix('.tar.partial')
    state('writing_full_archive')
    with tarfile.open(temporary,'w') as tar:
        for rel,source in sources.items():tar.add(source,arcname=rel,recursive=False)
        tar.add(BACKUP/'archive_manifest.json',arcname='preserved_controls_20261018/archive_manifest.json',recursive=False)
    state('verifying_full_archive')
    expected={d['path']:d for d in manifest['files']}
    with tarfile.open(temporary,'r:') as tar:
        actual=set()
        for m in tar:
            require(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts,'Unsafe archive member')
            if m.name not in expected:continue
            h=hashlib.sha256();f=tar.extractfile(m)
            while b:=f.read(8*1024*1024):h.update(b)
            require(m.size==expected[m.name]['bytes'] and h.hexdigest()==expected[m.name]['sha256'],'Archive content mismatch '+m.name)
            actual.add(m.name)
        require(actual==set(expected),'Archive members missing')
    temporary.replace(archive)
    ready={'created_at':now(),'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'file_count':len(selected),'checkpoint_count':21,'server_archive_verified':True,'no_original_files_removed':True}
    save(BACKUP/'backup_ready.json',ready);os.sync()
    state('waiting_for_verified_local_backup',backup=ready)
    return ready

def stop_instance(ready):
    ack=read(BACKUP/'local_backup_ack.json')
    require(ack['sha256']==ready['sha256'] and ack['bytes']==ready['bytes'] and ack.get('all_archive_members_verified') is True,'Invalid local backup acknowledgement')
    require(authorized(),'Shutdown authorization cancelled')
    require(not pipeline_running(),'Training still running')
    require(sha(Path('/usr/bin/shutdown'))==SHUTDOWN_SHA,'Platform shutdown command changed')
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    require(not gpu.stdout.strip(),'GPU compute process remains; keep server on')
    supervisors=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=[a.decode() for a in p.read_bytes().split(b'\0') if a]
            if args==['/bin/supervisord','-c','/init/supervisor/supervisor.ini']:supervisors.append(int(p.parent.name))
        except (FileNotFoundError,PermissionError,UnicodeDecodeError):continue
    require(len(supervisors)==1,'Unexpected platform supervisor identity')
    request={'requested_at':now(),'local_backup_ack':ack,'supervisor_pid':supervisors[0],'action':'SIGTERM platform supervisord, matching platform shutdown stop action; no file deletion','backup':ready}
    save(BACKUP/'shutdown_requested.json',request)
    state('shutdown_scheduled',shutdown=request,delay_seconds=60);os.sync()
    time.sleep(60)
    require(authorized(),'Shutdown authorization cancelled during delay')
    require(not pipeline_running(),'Training process appeared before shutdown')
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),'GPU became busy')
    state('invoking_platform_shutdown',supervisor_pid=supervisors[0]);os.sync()
    os.kill(supervisors[0],signal.SIGTERM)
    time.sleep(5)
    state('platform_stop_signal_sent')

def main():
    require(authorized(),'No current shutdown authorization')
    (TASK/'logs/preserve_controls_shutdown.lock').mkdir()
    (TASK/'logs/preserve_controls_shutdown.pid').write_text(str(os.getpid())+'\n')
    state('waiting_for_controls',armed_at=now(),policy='Successful twelve-stage completion, verified full archive and local acknowledgement required before shutdown')
    while pipeline_running():
        require(authorized(),'Shutdown authorization cancelled')
        time.sleep(10)
    ready=preserve()
    while not (BACKUP/'local_backup_ack.json').exists():
        require(authorized(),'Shutdown authorization cancelled')
        time.sleep(5)
    stop_instance(ready)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('blocked_server_left_on',error=str(exc),traceback=traceback.format_exc())
        raise
