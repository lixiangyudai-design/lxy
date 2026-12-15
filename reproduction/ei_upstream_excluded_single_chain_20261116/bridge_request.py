"""Send one logged request to the credential-in-RAM bridge; no credentials here."""
from pathlib import Path
import json,time,uuid,argparse
HERE=Path(__file__).resolve().parent

def request(data,wait_seconds=60):
    log=HERE/'bridge_persistent_stdout.log'
    offset=log.stat().st_size if log.exists() else 0
    identifier=uuid.uuid4().hex
    file=HERE/'commands'/f'{identifier}.json'
    file.write_text(json.dumps(data,ensure_ascii=True),encoding='utf-8')
    trace=HERE/'request_receipts';trace.mkdir(exist_ok=True)
    (trace/f'{identifier}_request.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    deadline=time.monotonic()+wait_seconds
    while time.monotonic()<deadline:
        if log.exists():
            with log.open('rb') as f:f.seek(offset);content=f.read().decode('utf-8')
            for line in content.splitlines():
                try:result=json.loads(line)
                except ValueError:continue
                if result.get('op')==data['op'] or result.get('status')=='error':
                    (trace/f'{identifier}_response.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
                    return result
        time.sleep(.2)
    raise TimeoutError('No completed bridge receipt yet; request may still be executing. Do not blindly resubmit.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('request_file');parser.add_argument('--wait',type=int,default=60)
    args=parser.parse_args();print(json.dumps(request(json.loads(Path(args.request_file).read_text(encoding='utf-8-sig')),args.wait),ensure_ascii=True))
