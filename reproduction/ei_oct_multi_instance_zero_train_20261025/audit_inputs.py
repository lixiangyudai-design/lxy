"""Only formal train/val image references; hashes and decodes, no model/gradient."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,random,sys
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
def sha(data):return hashlib.sha256(data).hexdigest()
def write(name,data):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def wc(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
settings=json.loads((ROOT/'reproduction/settings.json').read_text())
cfg=json.loads(Path(settings['configs']['fusion']).read_text())
raw=Path(settings['image_root'])
sources={};records=[];image_sources=defaultdict(list);summary={}
for split,collection in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
    p=ROOT/'datasplit'/collection/'anno.txt';blob=p.read_bytes();sources[str(p)]=sha(blob)
    lines=[x for x in blob.decode().splitlines() if x.strip()]
    seen={}
    for line_no,line in enumerate(lines,1):
        key,label=line.rsplit('\t',1)
        if key not in seen:seen[key]=dict(label=label,first_line=line_no,occurrences=0)
        assert seen[key]['label']==label
        seen[key]['occurrences']+=1
    hist=Counter();cfphist=Counter();multi=0
    for i,(key,v) in enumerate(seen.items(),1):
        cfp,octs=[part.split(' ') for part in key.split(',')]
        hist[len(octs)]+=1;cfphist[len(cfp)]+=1;multi+=len(octs)>1
        records.append(dict(split=split,record_index=i,record_id=key,label=v['label'],first_annotation_line=v['first_line'],
            balanced_occurrences=v['occurrences'],CFP_candidates=len(cfp),OCT_candidates=len(octs),
            unique_OCT_path_references=len(set(octs)),CFP_paths=cfp,OCT_paths=octs,
            same_formal_record=True,patient_eye_visit_identity='UNKNOWN_NOT_INFERRED'))
        for modality,paths in [('CFP',cfp),('OCT',octs)]:
            for index,path in enumerate(paths):
                image_sources[path].append(dict(split=split,record_index=i,modality=modality,candidate_index=index))
    summary[split]=dict(rows=len(lines),unique_records=len(seen),OCT_histogram=dict(hist),CFP_histogram=dict(cfphist),multi_OCT_records=multi)
assert summary['train']['unique_records']==610 and summary['val']['unique_records']==79
assert summary['train']['multi_OCT_records']==256 and summary['val']['multi_OCT_records']==37
images={};groups_bytes=defaultdict(list);groups_pixels=defaultdict(list);groups_file=defaultdict(list)
for rel,uses in image_sources.items():
    path=raw/rel;blob=path.read_bytes();st=path.stat()
    image=cv2.imdecode(np.frombuffer(blob,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise RuntimeError('Cannot decode authorized image '+rel)
    byte_hash=sha(blob);pixel_hash=sha(str(image.shape).encode()+image.tobytes())
    inode_key=f'{st.st_dev}:{st.st_ino}'
    images[rel]=dict(relative_path=rel,path=str(path),bytes=len(blob),file_SHA256=byte_hash,decoded_shape=list(image.shape),
        decoded_pixel_SHA256=pixel_hash,file_identity=inode_key,reference_count=len(uses),references=uses)
    groups_bytes[byte_hash].append(rel);groups_pixels[pixel_hash].append(rel);groups_file[inode_key].append(rel)
    sources[str(path)]=byte_hash
duplicates=[]
for kind,groups in [('EXACT_FILE_BYTES',groups_bytes),('EXACT_DECODED_PIXELS',groups_pixels),('SAME_FILESYSTEM_OBJECT',groups_file)]:
    for key,paths in groups.items():
        if len(paths)>1:duplicates.append(dict(type=kind,key=key,paths=paths))
for row in records:
    group=[images[p] for p in row['OCT_paths']]
    row['unique_OCT_file_objects']=len({x['file_identity'] for x in group})
    row['unique_OCT_byte_hashes']=len({x['file_SHA256'] for x in group})
    row['unique_OCT_decoded_pixel_hashes']=len({x['decoded_pixel_SHA256'] for x in group})
    row['duplicate_reference_within_record']=len(set(row['OCT_paths']))!=len(row['OCT_paths'])
    row['duplicate_file_bytes_within_record']=row['unique_OCT_byte_hashes']!=len(row['OCT_paths'])
    row['duplicate_pixels_within_record']=row['unique_OCT_decoded_pixel_hashes']!=len(row['OCT_paths'])
    row['deterministic_CFP']=sorted(row['CFP_paths'])[0]
    row['deterministic_OCT']=sorted(row['OCT_paths'])[0]
    row['current_actual_I']=1
csv_rows=[dict(r,CFP_paths='|'.join(r['CFP_paths']),OCT_paths='|'.join(r['OCT_paths'])) for r in records]
wc('逐记录候选图像数量.csv',csv_rows)
write('authorized_records.json',records)
write('candidate_image_manifest.json',images)
write('duplicate_image_groups.json',duplicates)
summary['image_checks']=dict(unique_path_references=len(images),all_decoded=True,duplicates=duplicates,
    record_internal_duplicate_reference_count=sum(r['duplicate_reference_within_record'] for r in records),
    record_internal_duplicate_file_count=sum(r['duplicate_file_bytes_within_record'] for r in records),
    record_internal_duplicate_pixel_count=sum(r['duplicate_pixels_within_record'] for r in records))

# Real loader, one train batch and one val batch; no model is constructed.
from data import build_dataloader
import torch,copy
rs=random.getstate();nps=np.random.get_state();ts=torch.get_rng_state()
try:
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    for split,collection,training in [('train','mmc-amd_train_balance',True),('val','mmc-amd_val',False)]:
        loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],collection,cfg['paths']['mapping_path'],training)
        ids,xs,y=next(iter(loader))
        assert all(tuple(x.shape)==(8,1,3,448,448) for x in xs.values())
        summary[split]['real_CPU_loader_batch_shapes']={str(k):list(v.shape) for k,v in xs.items()}
        summary[split]['loader_probe_record_ids']=list(ids)
        summary[split]['loader_probe_labels']=y.tolist()
finally:
    random.setstate(rs);np.random.set_state(nps);torch.set_rng_state(ts)
for name in ['nets/ei_fusion.py','nets/base_net.py','nets/processor.py','nets/peft/mor.py','data/dataset.py','data/dataloader.py',
             'data/augmentation.py','reproduction/smsa_patch_adapter.py','reproduction/demo_metric_audit_20261022/single_label_metrics.py']:
    sources[str(ROOT/name)]=sha((ROOT/name).read_bytes())
write('input_verification_summary.json',summary)
write('input_source_SHA256.json',sources)
print(json.dumps(dict(state='INPUT_CHECK_COMPLETE',train_multi=256,val_multi=37,
    image_checks={k:v for k,v in summary['image_checks'].items() if k!='duplicates'},duplicate_groups=len(duplicates),
    shapes={s:summary[s]['real_CPU_loader_batch_shapes'] for s in ('train','val')}),ensure_ascii=False))
