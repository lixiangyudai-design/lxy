"""Independent local verification of current TRAIN cache, not model inference."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from class_evidence_pool import ClassEvidenceResidualPool,frozen_fusion
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];D=HERE/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
p=read(HERE/'protocol_locked.json');receipt=read(D/'completed.json')
for name,digest in receipt['outputs'].items():assert sha(D/name)==digest,name
for rel,digest in p['input_SHA256'].items():assert sha(ROOT/rel)==digest,rel
check=read(D/'precheck.json');assert check['checkpoint_SHA256']==p['checkpoint_SHA256']
z=dict(np.load(D/'fit488_per_image_cache.npz',allow_pickle=False))
formal=[line.rsplit('\t',1) for line in (ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/collections/fit_unique/anno.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
mapping={'no_amd':0,'dry_amd':1,'pcv':2,'wet_amd':3}
assert z['ids'].tolist()==[rid for rid,label in formal]
assert z['labels'].tolist()==[mapping[label] for rid,label in formal]
assert len(set(z['ids']))==len(z['ids'])==488
assert z['features'].shape==(int(z['counts'].sum()),768)
assert z['per_image_scores'].shape==(len(z['features']),4)
assert np.array_equal(np.diff(z['offsets']),z['counts'])
for i,rid in enumerate(z['ids']):assert z['paths'][z['offsets'][i]:z['offsets'][i+1]].tolist()==sorted(str(rid).split(',')[1].split())
h=torch.from_numpy(z['features']);s=torch.from_numpy(z['per_image_scores']);native=torch.from_numpy(z['OCT'])
bags=[h[a:b] for a,b in zip(z['offsets'][:-1],z['offsets'][1:])]
scores=[s[a:b] for a,b in zip(z['offsets'][:-1],z['offsets'][1:])]
torch.set_num_threads(2);torch.manual_seed(0);pool=ClassEvidenceResidualPool()
with torch.no_grad():
    answer=pool(bags,scores,native)
    final,_=frozen_fusion(torch.from_numpy(z['CFP']),answer['corrected'],torch.from_numpy(z['route']))
assert torch.count_nonzero(answer['delta'])==0
assert np.array_equal(answer['corrected'].numpy(),z['OCT'])
assert np.array_equal(final.numpy(),z['mean_fused'])
save('local_verification.json',dict(state='PASS',files_SHA256=True,input_sources_unchanged=True,
    record_ids_labels_paths_offsets=True,records=488,instances=len(h),
    class_counts={k:int(np.sum(z['labels']==v)) for k,v in mapping.items()},
    CPU_cache_fusion_bitwise_replay=True,initialized_fusion_max_abs=0.0,
    remote_native_CUDA_check=check['state'],training=False,dev_read=False,Test=False))
print(json.dumps({'verification':'PASS','records':488,'instances':len(h),'max_difference':0.0}))
