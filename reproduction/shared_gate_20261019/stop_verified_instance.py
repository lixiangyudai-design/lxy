"""Task-owned one-time platform stop after verified successful completion.

No deletion, training, model changes, process-name killing or automatic retries.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
OUT=TASK/'code/reproduction/shared_gate_20261019'
COMMAND=['/bin/supervisord','-c','/init/supervisor/supervisor.ini']

def now():return datetime.now().astimezone().isoformat()
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(v,m):
    if not v:raise RuntimeError(m)
def save(name,data):
    p=OUT/name
    require(not p.exists(),'Refusing duplicate shutdown record '+name)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)
def identity():
    found=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
            if args==COMMAND:
                start=(p.parent/'stat').read_text().rsplit(') ',1)[1].split()[19]
                found.append({'pid':int(p.parent.name),'starttime':start,'command':args})
        except (FileNotFoundError,PermissionError,UnicodeDecodeError):continue
    require(len(found)==1,'Unexpected platform supervisor identity')
    return found[0]
def prechecks(audit_sha,report_sha):
    require(sha(OUT/'server_completion_audit.json')==audit_sha,'Completion audit changed')
    require(sha(OUT/'completion_analysis.md')==report_sha,'Reviewed result report changed')
    audit=read(OUT/'server_completion_audit.json');run=read(OUT/'run_started.json')
    require(audit['state']=='verified' and audit['pipeline_exit']==0,'Unverified completion')
    require(int((TASK/'logs/shared_gate_control_20261019.exit').read_text())==0,'Pipeline exit not zero')
    require(not Path('/proc/'+str(run['pid'])).exists(),'Training PID still exists')
    require(not (OUT/'run_failed.json').exists(),'Training failed')
    summary=read(OUT/'summary.json');require(summary['state']=='completed','Missing completed summary')
    for s in range(3):
        c=read(OUT/f'seed{s}/completed.json')
        require(c['state']=='completed' and c['steps']==1470,'Incomplete seed')
        require(c['frozen_state_unchanged'] and c['input_files_unchanged'] and all(c['delta_reconstruction_verified'].values()),'Invalid integrity receipt')
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    require(not gpu,'GPU task remains; leave server on')
    return identity()
def main():
    p=argparse.ArgumentParser();p.add_argument('--audit-sha',required=True);p.add_argument('--report-sha',required=True);p.add_argument('--check-only',action='store_true');args=p.parse_args()
    current=prechecks(args.audit_sha,args.report_sha)
    if args.check_only:
        print(json.dumps({'checks':'passed','supervisor':current,'no_stop_performed':True}),flush=True);return
    request={'requested_at':now(),'supervisor':current,'audit_sha256':args.audit_sha,'reviewed_report_sha256':args.report_sha,
             'delay_seconds':60,'action':'SIGTERM exact verified platform supervisor; preserve all files','stop_script_pid':os.getpid()}
    save('shutdown_requested.json',request);os.sync()
    time.sleep(60)
    require(prechecks(args.audit_sha,args.report_sha)==current,'Platform process identity changed')
    save('shutdown_invoking.json',{'time':now(),'supervisor':current,'signal':'SIGTERM'});os.sync()
    os.kill(current['pid'],signal.SIGTERM)
    save('shutdown_signal_sent.json',{'time':now(),'supervisor':current,'signal':'SIGTERM','syscall_returned':True});os.sync()

if __name__=='__main__':
    try:main()
    except Exception:
        if not (OUT/'shutdown_blocked.json').exists():save('shutdown_blocked.json',{'time':now(),'traceback':traceback.format_exc()})
        raise
