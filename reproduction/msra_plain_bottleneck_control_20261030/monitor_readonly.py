"""Read only this experiment's status; no process control or model execution."""
from pathlib import Path
import json,subprocess,re,time

ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017')
OUT=ROOT/'code/reproduction/msra_plain_bottleneck_control_20261030'
screen=OUT/'screen'
result={'checked_unix':time.time()}
for name in ['started','initialization','failed','completed']:
    p=screen/(name+'.json')
    if not p.exists():continue
    z=json.loads(p.read_text())
    if name=='initialization':
        result[name]={k:z.get(k) for k in ['base_parameter_sha256','new_parameters','preflight_initial_state_matches']}
    elif name=='completed':
        result[name]={k:z.get(k) for k in ['state','time','iterations','checkpoint_sha256','adapter_parameters_changed','frozen_state_unchanged','source_inputs_unchanged']}
    else:result[name]=z
    if name=='started':
        proc=Path('/proc')/str(z['pid'])
        result['actual_process']={'exists':proc.exists()}
        if proc.exists():
            result['actual_process'].update(cmdline=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(),state=(proc/'stat').read_text().split()[2])
result['validation']=[]
for p in sorted(screen.glob('validation_step*.json')):
    z=json.loads(p.read_text());m=z.get('canonical_softmax_metrics',{})
    result['validation'].append({'step':z['iteration'],'raw_mAP':z['metrics']['mAP'],'mAP':m.get('mAP'),'mAUC':m.get('mAUC'),'mS2':m.get('mS2'),'accuracy':m.get('accuracy'),'recall':m.get('recall')})
for tag in ['preflight','screen']:
    p=ROOT/f'logs/plain_bottleneck_seed0_{tag}_20261030.exit'
    if p.exists():result[tag+'_exit']=p.read_text().strip()
p=ROOT/'logs/plain_bottleneck_seed0_screen_20261030.log'
if p.exists():
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-1800));tail=f.read().decode(errors='replace')
    result['log_tail']=tail
result['gpu']=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
print(json.dumps(result))
