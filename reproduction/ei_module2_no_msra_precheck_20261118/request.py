"""Use the existing credential-in-RAM transport; keep task receipts here."""
from pathlib import Path
import json,time,uuid,sys
HERE=Path(__file__).resolve().parent
BRIDGE=HERE.parent/'ei_module2_current_chain_precheck_20261118'
def request(data,timeout=55):
    log=BRIDGE/'ssh_receipts_persistent.jsonl';offset=log.stat().st_size if log.exists() else 0
    ident=uuid.uuid4().hex
    with (HERE/f'request_{ident}.json').open('x',encoding='utf-8') as f:json.dump(data,f)
    with (BRIDGE/'commands'/f'{ident}.json').open('x',encoding='utf-8') as f:json.dump(data,f)
    limit=time.monotonic()+timeout
    while time.monotonic()<limit:
        if log.exists():
            with log.open('rb') as f:f.seek(offset);raw=f.read().decode('utf-8')
            for line in raw.splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('op')==data['op'] or r.get('status')=='error':
                    with (HERE/f'receipt_{ident}.json').open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
                    return r
        time.sleep(.2)
    raise TimeoutError('Request queued; check shared bridge before resubmitting')
if __name__=='__main__':print(json.dumps(request(json.loads(sys.argv[1])),ensure_ascii=True))
