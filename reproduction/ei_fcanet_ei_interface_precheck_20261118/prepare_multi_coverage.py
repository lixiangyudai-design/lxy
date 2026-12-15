"""Document a metadata-only coverage supplement; preserve the completed first batch."""
from pathlib import Path
import json,hashlib,ast
import numpy as np
H=Path(__file__).resolve().parent;D=H/'multi_OCT_coverage'
assert not D.exists();D.mkdir()
source=H.parent/'ei_full_cls_train390_readout_20261118/verified_download/train390_outputs.npz'
z=dict(np.load(source,allow_pickle=False));selected=[];selection=[]
for c in range(4):
    choices=np.flatnonzero((z['labels']==c)&(z['counts']>1))
    mode='first two multi-OCT records of this class in existing order'
    if len(choices)<2:
        choices=np.flatnonzero(z['labels']==c);mode='no two multi-OCT available; first two records of class'
    take=choices[:2].tolist();assert len(take)==2
    selected.extend(take);selection.append(dict(class_index=c,rule=mode,indices=take))
assert len(set(selected))==8 and any(z['counts'][selected]>1) and any(z['counts'][selected]==1)
protocol=json.loads((H/'protocol_locked.json').read_text())
protocol.update(selected_indices=selected,records='metadata-only class coverage supplement: two per class; prefer first multi-OCT records',
    record_ids=z['ids'][selected].tolist(),OCT_counts=z['counts'][selected].tolist(),
    reason='first fixed batch completed but contained only K=1; verify genuine bag pooling and all classes without any update',
    selection=selection,storage='/root/'+H.name+'/multi_OCT_coverage')
for name in ['gate.py','FcaNet_layer.py','AUTHOR_LICENSE']:
    with (D/name).open('xb') as f:f.write((H/name).read_bytes())
code=(H/'probe_ei.py').read_text(encoding='utf-8')
old="ids,xs,y=next(iter(loader));assert len(ids)==8 and list(ids)==reference['ids'][:8].tolist()"
new="selected=p['selected_indices'];from torch.utils.data._utils.collate import default_collate\n    ids,xs,y=default_collate([loader.dataset[int(i)] for i in selected]);assert len(ids)==8 and list(ids)==reference['ids'][selected].tolist()"
assert code.count(old)==1;code=code.replace(old,new)
for key in ['mean','single','CFP_CLS','OCT_mean_CLS']:
    old=f"reference['{key}'][:8]";new=f"reference['{key}'][selected]"
    assert code.count(old)==1;code=code.replace(old,new)
ast.parse(code)
with (D/'probe_ei.py').open('x',encoding='utf-8') as f:f.write(code)
with (D/'protocol_locked.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
with (D/'coverage_amendment.json').open('x',encoding='utf-8') as f:json.dump(dict(
    original_first_batch_completed=True,original_first_batch_all_single=True,
    clinical_performance_or_errors_used_for_selection=False,training_updates=0,
    original_probe_SHA256=hashlib.sha256((H/'probe_ei.py').read_bytes()).hexdigest(),
    supplemental_probe_SHA256=hashlib.sha256(code.encode()).hexdigest(),
    changes='only deterministic training record selection and matching cache row indices; model/gate/loss checks unchanged',
    selected_indices=selected,OCT_counts=protocol['OCT_counts'],class_counts=[2,2,2,2]),f,ensure_ascii=False,indent=2)
print(json.dumps(dict(selected_indices=selected,OCT_counts=protocol['OCT_counts'],class_counts=[2,2,2,2]),ensure_ascii=True))
