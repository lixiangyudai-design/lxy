"""Download text source snapshots only; never import or execute author modules."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json,datetime
P=Path(__file__).resolve().parent;ROOT=P.parents[1];R=ROOT/'reproduction';repo='OverfitFlow/Trust4Conflict'
def get(u):
    with urlopen(Request(u,headers={'User-Agent':'EI-read-only-referral-audit'}),timeout=30) as r:return r.read()
def sha(b):return hashlib.sha256(b).hexdigest()
commit=json.loads(get(f'https://api.github.com/repos/{repo}/commits/main'))['sha'];sources=[]
for n in ['README.md','Trust/models/etf.py','Trust/models/util.py','Trust/models/tf.py','Trust/util.py','Trust/train.py']:
    u=f'https://raw.githubusercontent.com/{repo}/{commit}/{n}';b=get(u);name=n.replace('/','__')+'.snapshot.txt'
    with (P/name).open('xb') as f:f.write(b)
    sources.append(dict(path=n,url=u,commit=commit,SHA256=sha(b),snapshot=name,executed=False))
inputs=[R/'tmf_correctness_objective_control_20261105'/n for n in ['calibration.py','run.py','protocol.json','正确性监督单因素对照报告.md']]
inputs += [R/'pdf_reliability_initialization_precheck_20261105'/n for n in ['reliability.py','可靠性可学习性与初始化核验报告.md']]
inputs += [R/'tmf_relative_ranking_control_20261106'/n for n in ['model.py','prepare.py','相对可靠性排序对照报告.md']]
inputs += [R/'cdra_formal_entry_single_screen_20261113'/n for n in ['cdra_entry.py','isolated_readout.py','median_readout.py','protocol.json']]
seen={str(p):sha(p.read_bytes()) for p in inputs}
with (P/'source_manifest.json').open('x',encoding='utf-8') as f:json.dump(dict(retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),repo=repo,commit=commit,external_sources=sources,local_inputs=seen,scope='Static text only. No data arrays, model construction, autograd, parameter update, GPU/server or Test access.'),f,ensure_ascii=False,indent=2)
print(json.dumps(dict(commit=commit,source_files=len(sources),local_files=len(inputs))))
