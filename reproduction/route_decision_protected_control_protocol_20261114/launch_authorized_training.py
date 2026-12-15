"""Launch the fixed three-arm run once; preserve stdout, stderr and exit receipt."""
from pathlib import Path
import subprocess,json,hashlib,datetime,time,sys
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pre=json.loads((P/'preflight_receipt.json').read_text(encoding='utf-8'))
assert sha(P/'controlled_fit.py')==pre['runner_SHA256']
assert sha(P/'training_protocol.json')==pre['protocol_SHA256']
assert not (P/'run').exists(), 'Existing run must not be overwritten or resumed automatically'
cmd=[sys.executable,str(P/'controlled_fit.py'),'--train']
stamp=lambda:datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
start=time.monotonic();started=stamp()
with (P/'authorized_training_launch.json').open('x',encoding='utf-8') as f:json.dump(dict(started_at=started,command=cmd,runner_SHA256=pre['runner_SHA256'],protocol_SHA256=pre['protocol_SHA256'],scope='Three pre-fixed arms, at most200 update opportunities each, no extra runs'),f,ensure_ascii=False,indent=2)
with (P/'authorized_training_console.log').open('x',encoding='utf-8') as f:
    proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=str(P))
receipt=dict(started_at=started,completed_at=stamp(),exit_code=proc.returncode,elapsed_seconds=time.monotonic()-start,completed_receipt_exists=(P/'run/completed.json').exists(),failed_receipt_exists=(P/'run/failed.json').exists(),automatic_retry=False)
with (P/'authorized_training_exit.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps(receipt,ensure_ascii=False))
sys.exit(proc.returncode)
