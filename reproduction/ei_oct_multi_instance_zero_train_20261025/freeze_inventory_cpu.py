"""CPU checkpoint metadata inventory only; no model, inference or training."""
from pathlib import Path
import csv,hashlib,json,torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
p=json.loads((HERE/'protocol.json').read_text())
r=json.loads((ROOT/'reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json').read_text())
h=hashlib.sha256()
with Path(r['checkpoint']).open('rb') as f:
    for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
assert h.hexdigest()==p['baseline_checkpoint_SHA256']
state=torch.load(r['checkpoint'],map_location='meta',weights_only=True,mmap=True)
rows=[dict(state_key=k,shape=str(list(v.shape)),dtype=str(v.dtype),numel=v.numel(),
           frozen_in_proposed_pool_only_training=True,
           kind='checkpoint state tensor; may be parameter or buffer; all preserved') for k,v in state.items()]
with (HERE/'冻结状态张量清单.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (HERE/'freeze_inventory_receipt.json').open('x') as f:
    json.dump(dict(state_tensor_count=len(rows),checkpoint_SHA256=h.hexdigest(),CPU_metadata_only=True,
                   future_trainable_names=['oct_instance_pool.V.weight','oct_instance_pool.V.bias','oct_instance_pool.w.weight'],
                   existing_EI_MSRA_states_trainable=0),f)
print(json.dumps({'state_tensor_count':len(rows),'CPU_metadata_only':True}))
