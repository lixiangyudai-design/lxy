"""Metadata-only evidence capture. No torch, images, inference or training."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def new_json(name, obj):
    with (OUT/name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

start=time.perf_counter()
relative_inputs=[
    'nets/ei_fusion.py',
    'reproduction/ei_dsmil_patch_interface_20261108/median_readout.py',
    'reproduction/ei_dsmil_patch_interface_20261108/cache_engine.py',
    'reproduction/ei_module2_bag_consistent_revision_20261116/bag_data.py',
    'reproduction/ei_full_single_multi_cross_eval_20261117/训练与评价交叉诊断报告.md',
    'reproduction/ei_train_dev_oct_margin_20261118/训练与开发OCT边际核查报告.md',
    'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/collections/fit_unique/anno.txt',
    'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/collections/heldout122/anno.txt',
]
paths=[ROOT/p for p in relative_inputs]
manifest=json.loads((OUT/'source_manifest.json').read_text(encoding='utf-8'))
for item in manifest:
    p=ROOT/item['local']
    assert sha(p)==item['SHA256'], str(p)
    paths.append(p)
before={str(p):sha(p) for p in paths}
counts={}
for subset in ['fit_unique', 'heldout122']:
    p=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/collections'/subset/'anno.txt'
    lines=[x for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    records=[x.split('\t')[0] for x in lines]
    assert len(records)==len(set(records))
    counter=Counter(len(x.split(',')[1].split()) for x in records)
    counts[subset]={'unique_records':len(records), 'candidate_count_distribution':dict(sorted(counter.items())),
                    'median_correction_can_be_nonzero':sum(v for k,v in counter.items() if k>=3)}
new_json('local_evidence.json', {'candidate_counts':counts, 'source_boundary':'recent 488/122 experiment is EI without MSRA; older median implementation is a separate experiment',
    'proposal_status':'NOT_IMPLEMENTED_NOT_TRAINED_NOT_TESTED',
    'proposed_head':'Linear(768,16)+GELU+Linear(16,4)',
    'parameters_theoretical_only':768*16+16+16*4+4,
    'runtime_GPU_hours_peak_memory':'UNKNOWN'})
with (OUT/'输入文件SHA256.csv').open('x', encoding='utf-8-sig', newline='') as f:
    w=csv.writer(f);w.writerow(['path','SHA256','scope'])
    for p,h in before.items(): w.writerow([p,h,'READ_ONLY'])
assert all(sha(Path(p))==h for p,h in before.items())
new_json('execution_log.json', {'scope':'bounded paper and author-source review plus local source/annotation metadata',
    'command':'D:/python/python.exe reproduction/ei_module2_literature_design_20261118/prepare_design_evidence.py',
    'input_files':list(before), 'input_hashes_unchanged_at_completion':True,
    'source_downloads':'six small author code files; see source_manifest.json; never imported or executed',
    'model_forward':False,'training':False,'backpropagation':False,'Test_access':False,
    'raw_image_reads':False,'full_project_scan':False,'new_dependencies':False,
    'proposal_interface_test':'NOT_RUN','stop':'design review delivered; no experiment launched',
    'metadata_script_seconds':time.perf_counter()-start})
outputs=[OUT/'模块二文献借鉴与最小改造建议.md',OUT/'prepare_design_evidence.py',OUT/'local_evidence.json',
         OUT/'输入文件SHA256.csv',OUT/'execution_log.json',OUT/'source_manifest.json']
with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in outputs+paths:f.write(f'{sha(p)}  {p}\n')
print(json.dumps({'candidate_counts':counts, 'inputs_verified':len(before), 'training':False}, ensure_ascii=False))
