"""Watch this one chain and back up immutable outputs; never launch/retry training."""
from pathlib import Path
import sys,json,time,hashlib,csv,shutil,traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));from request import request
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+HERE.name
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def status(obj):
    with (HERE/'current_status.json').open('w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
    with (HERE/'monitor_snapshots.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
    print(json.dumps(obj,ensure_ascii=True),flush=True)
def remote_snapshot():
    script="""from pathlib import Path
import json,csv,os,hashlib
p=Path(REMOTE)
def read(q):return json.loads(q.read_text()) if q.is_file() else None
s={'stages':{},'complete':read(p/'chain_completed.json'),'export':read(p/'calibration_export_completed.json'),'failed':[]}
for stage in ['CFP','OCT','EI']:
 d=p/'stages'/stage
 row={'started':read(d/'started.json'),'completed':read(d/'completed.json'),'last_training':None}
 if (d/'training_loss.csv').is_file():
  with (d/'training_loss.csv').open() as f:lines=list(csv.DictReader(f))
  if lines:row['last_training']=lines[-1]
 s['stages'][stage]=row
for q in p.glob('FAILED_*.json'):s['failed'].append({'file':q.name,'details':read(q)})
print(json.dumps(s))
""".replace('REMOTE',repr(REMOTE),1)
    cmd="/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python -c '"+script.replace("'","'\\''")+"'"
    rec=request({'op':'exec','command':cmd,'timeout':20},timeout=50)
    assert rec.get('exit_code')==0,rec
    return json.loads(rec['stdout'])
def download(rel,expected=None):
    local=HERE/'verified_download'/rel
    if local.exists():
        if expected:assert digest(local)==expected,rel
        return
    local.parent.mkdir(parents=True,exist_ok=True)
    receipt=request({'op':'get','remote':REMOTE+'/'+rel,'local':str(local)},timeout=1800)
    assert receipt.get('status')=='downloaded',receipt
    if expected:assert digest(local)==expected,rel
    with (HERE/'backup_manifest.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'relative':rel,'SHA256':digest(local),'bytes':local.stat().st_size,'remote_receipt_match':bool(expected)})+'\n')
def final_report(snap):
    d=HERE/'verified_download'
    with (d/'calibration_metrics.csv').open(encoding='utf-8-sig') as f:metrics=list(csv.DictReader(f))
    with (d/'calibration_branch_coverage.csv').open(encoding='utf-8-sig') as f:coverage=list(csv.DictReader(f))
    report='# 原EI390训练与97条校准诊断\n\n实际链路已完成，三个固定预算阶段均完成；不含MSRA或任何新模块，没有开发集/Test前向。\n\n'
    report+='一条已知重复图像的校准记录在启动前隔离。有效用途为390训练、97校准、122原开发、1隔离；原划分及修正证据均保留。\n\n'
    report+='|校准条件|正确数|mAP|mAUC|Macro-F1|\n|---|---:|---:|---:|---:|\n'
    for r in metrics:report+=f"|{r['condition']}|{r['correct']}/97|{100*float(r['mAP']):.4f}%|{100*float(r['mAUC']):.4f}%|{100*float(r['F1']):.4f}%|\n"
    report+='\n|两路证据情况|数量|其中融合错误|\n|---|---:|---:|\n'
    for r in coverage:report+=f"|{r['group']}|{r['N']}|{r['fusion_wrong']}|\n"
    report+='\n本轮用途是监督覆盖诊断，不是新模块有效性实验。校准记录未进入新上游训练；它们可能参与过历史研究，患者独立性未知，dry仅3条，不能称为新的独立患者泛化证据。不能把新上游分数与旧101/122直接相减归因模块，也不根据校准错误自动训练选择头。\n'
    report+='\n原始输出、逐类指标、逐记录情况、完整检查点和哈希回执见verified_download。所有后续模块训练均未启动。\n'
    with (HERE/'训练完成与校准诊断报告.md').open('x',encoding='utf-8') as f:f.write(report)
def main():
    assert shutil.disk_usage(HERE).free>4*1024**3,'Local checkpoint backup requires4GiB free'
    last=None
    while True:
        snap=remote_snapshot();summary={'time_unix':time.time(),'state':'RUNNING','stages':{},'training_chain_complete':bool(snap['complete']),'failed':snap['failed']}
        for stage,r in snap['stages'].items():
            summary['stages'][stage]={'started':bool(r['started']),'completed':bool(r['completed']),'last_training':r['last_training']}
            if r['completed']:
                for name in ['started.json','initialization.json','training_loss.csv','completed.json']:download(f'stages/{stage}/{name}')
                download(f'checkpoints/{stage}/runs_0/best_model.pkl',r['completed']['checkpoint_SHA256'])
        status(summary)
        if snap['failed']:
            for row in snap['failed']:download(row['file'])
            download('chain.log');return
        if snap['complete']:
            for name,digest_value in snap['export']['outputs_SHA256'].items():download(name,digest_value)
            for name in ['chain_started.json','chain_completed.json','calibration_export_started.json','calibration_export_completed.json','runtime_verified.json','chain.log']:download(name)
            final_report(snap);status(dict(summary,state='COMPLETE_BACKED_UP_STOPPED'));return
        time.sleep(45)
if __name__=='__main__':
    try:main()
    except Exception:
        status(dict(state='MONITOR_NEEDS_ATTENTION_NO_TRAINING_RETRY',traceback=traceback.format_exc()));raise
