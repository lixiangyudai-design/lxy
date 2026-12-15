"""Static source snapshots and historical training-batch metadata only."""
from pathlib import Path
import urllib.request,json,hashlib,csv,datetime
P=Path(__file__).resolve().parent;ROOT=P.parents[1];R=ROOT/'reproduction'
read={};manifest=[]
def sha(b):return hashlib.sha256(b).hexdigest()
def local(p):
    b=p.read_bytes();read[str(p)]=sha(b);return b
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'EI-read-only-source-audit'}),timeout=30) as r:return r.read()
for repo,branch,files in [('tianheyu927/PCGrad','master',['README.md','PCGrad_tf.py']),('Cranial-XIX/CAGrad','main',['README.md','nyuv2/utils.py'])]:
    commit=json.loads(get(f'https://api.github.com/repos/{repo}/commits/{branch}'))['sha']
    for fn in files:
        url=f'https://raw.githubusercontent.com/{repo}/{commit}/{fn}';b=get(url)
        target=P/(repo.split('/')[-1]+'__'+fn.replace('/','__')+'.snapshot.txt')
        with target.open('xb') as f:f.write(b)
        manifest.append(dict(repo=repo,commit=commit,file=fn,url=url,SHA256=sha(b),local_file=target.name,executed=False))
for fn in ['run_single.py','cdra_entry.py','protocol.json']:
    local(R/'cdra_formal_entry_single_screen_20261113'/fn)
local(ROOT/'nets/optimizer.py')
for f in ['analysis_summary.json','analysis_receipt.json']:
    local(R/'cdra_class_gradient_attribution_20261113/native_analysis'/f)
local(R/'cdra_class_gradient_attribution_20261113/native_cuda/gradient_runtime_receipt.json')
mapping=json.loads(local(ROOT/'datasplit/mapping_mmc-amd.json'))
pairs=[x.split('\t') for x in local(ROOT/'datasplit/mmc-amd_train_balance/anno.txt').decode().splitlines() if x]
unique=dict((rid,mapping[label]) for rid,label in pairs);ys=list(unique.values())
logs=[json.loads(x) for x in local(R/'cdra_formal_entry_single_screen_20261113/verified_download/training_log.jsonl').decode().splitlines() if x]
assert len(unique)==610 and len(pairs)==1168 and len(logs)==147
rows=[]
for x in logs:
    labels=[ys[i] for i in x['train_record_indices']];n=[labels.count(c) for c in range(4)]
    assert len(labels)==8
    rows.append(dict(step=x['step'],no_amd=n[0],dry=n[1],pcv=n[2],wet=n[3],all_four_present=all(n),pcv_wet_present=n[2]>0 and n[3]>0,lr=x['lr']))
with (P/'historical_batch_class_coverage.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary=dict(steps=len(rows),all_four_present=sum(x['all_four_present'] for x in rows),missing_dry=sum(x['dry']==0 for x in rows),missing_pcv=sum(x['pcv']==0 for x in rows),missing_wet=sum(x['wet']==0 for x in rows),pcv_wet_both_present=sum(x['pcv_wet_present'] for x in rows),counts_histogram={str(k):sum(sum(x[c]>0 for c in ['no_amd','dry','pcv','wet'])==k for x in rows) for k in range(1,5)},no_training=True,no_model_forward=True,no_new_gradients=True,no_validation_arrays=True,no_Test=True)
with (P/'batch_coverage_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2)
with (P/'source_manifest.json').open('x',encoding='utf-8') as f:json.dump(dict(retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),external_sources=manifest,local_inputs=read),f,indent=2)
assert all(sha(Path(p).read_bytes())==h for p,h in read.items())
print(json.dumps(summary));print(json.dumps(manifest))
