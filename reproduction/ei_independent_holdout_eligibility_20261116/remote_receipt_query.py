from pathlib import Path
import json,hashlib
root=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
receipts=[]
for run in [0,1,2]:
 p=root/f'reproduction/completed/fusion_test_run{run}.json'
 r=dict(path=str(p),exists=p.is_file())
 if p.is_file():
  assert p.stat().st_size<16384
  d=json.loads(p.read_text())
  assert not any(k.lower() in ['labels','predictions','logits','probabilities','scores','targets'] for k in d)
  r.update(SHA256=hashlib.sha256(p.read_bytes()).hexdigest(),metadata={k:d[k] for k in ['state','run_id','config','official_probability_and_rounding_protocol'] if k in d})
 receipts.append(r)
known=[]
for name in ['mmc-amd_train','mmc-amd_train_balance','mmc-amd_val','mmc-amd_test','mmc-amd-splitAP-train','mmc-amd-splitAP-val']:
 p=root/'datasplit'/name
 known.append(dict(path=str(p),directory_exists=p.is_dir(),contents_opened=False))
print(json.dumps(dict(scope='Only exact execution-completion receipt metadata and directory stat; no test annotations, arrays, images, metrics, model/GPU/training.',receipts=receipts,known_collection_directory_presence=known)))
