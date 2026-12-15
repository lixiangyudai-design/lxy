"""Metadata-only positive-allowlist scan. No images, Test assets, models or inference."""
from pathlib import Path
import os,json,hashlib,re,sys,csv
from datetime import datetime
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];SERVER=ROOT.as_posix().startswith('/root/')
SIDE='server' if SERVER else 'local';READS={}
def sha(p):
 p=Path(p);h=hashlib.sha256(p.read_bytes()).hexdigest();READS[str(p)]=h;return h
def js(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,x):
 with (P/name).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def csvsave(name,rows):
 with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
sha(__file__);mapping=js(ROOT/'datasplit/mapping_mmc-amd.json')
known=[ROOT/'README.md',ROOT/'REPRODUCTION.md',ROOT/'data/dataset.py',ROOT/'data/dataloader.py',ROOT/'reproduction/settings.json',ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json']
pattern=re.compile(r'patient_id|subject_id|eye_id|laterality|visit_id|exam_id|patient|subject|visit|exam.?date|患者|眼别|配对|检查日期|划分',re.I)
files=[];hits=[]
for f in known:
 if not f.is_file():continue
 h=sha(f);text=f.read_text(encoding='utf-8-sig');files.append({'path':str(f),'role':'configuration_or_code_or_document','sha256':h,'read':'full text, identity-related evidence only'})
 # Do not export historical test-related lines from general reproduction notes.
 for i,s in enumerate(text.splitlines(),1):
  if pattern.search(s) and not re.search(r'test|测试',s,re.I):hits.append({'path':str(f),'line':i,'text':s})
# Names only, prune BEFORE walking sensitive trees; never enumerate image files.
scanroot=ROOT.parent if SERVER else ROOT
prune={'imagedata','imgdata','images','venv','.git','__pycache__','node_modules','weights','out','outputs','models','logs','ssh_runtime'}
found=[];candidate_headers=[]
for current,dirs,fnames in os.walk(scanroot,topdown=True,followlinks=False):
 dirs[:]=[n for n in dirs if 'test' not in n.lower() and n.lower() not in prune and not (Path(current)/n).is_symlink()]
 base=Path(current)
 if base.name.lower() in ['subjectsets','eyesets','imagesets']:
  found.append({'path':str(base),'files':[n for n in fnames if 'test' not in n.lower()],'content_read':False})
 for name in fnames:
  low=name.lower()
  if 'test' in low:continue
  if re.search(r'(patient|subject|laterality|visit|exam|pair.?map|metadata|manifest)',low) and Path(name).suffix.lower() in ['.csv','.tsv','.xlsx','.json','.txt']:
   # Inventory only: experimental analyses are not primary patient mappings.
   candidate_headers.append({'path':str(base/name),'content_read':False,'provenance':'experiment_derived' if 'reproduction' in (base/name).parts else 'unclassified_metadata_candidate'})
# Read only known train/val metadata cache, not recursively discovered assets.
meta_path=ROOT/'reproduction/demo_paired_screen_20261022/cache/metadata.pt'
if not meta_path.exists():meta_path=ROOT/'reproduction/demo_paired_screen_20261022/verified_download/cache/metadata.pt'
sha(meta_path);meta=torch.load(meta_path,map_location='cpu',weights_only=True)
records=[];summary={};coverage=[];splits={}
for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
 path=ROOT/'datasplit'/folder/'anno.txt';h=sha(path);raw=[l.split('\t') for l in path.read_text().splitlines() if l];unique={}
 for row in raw:
  assert len(row)==2 and row[1] in mapping
  assert row[0] not in unique or unique[row[0]]==row[1];unique[row[0]]=row[1]
 assert set(unique)==set(meta[split]['ids']) and all(mapping[unique[i]]==int(y) for i,y in zip(meta[split]['ids'],meta[split]['labels']))
 splits[split]=set(unique);count={c:sum(v==c for v in unique.values()) for c in mapping};balanced={c:sum(v==c for _,v in raw) for c in mapping}
 summary[split]={'unique_records':len(unique),'annotation_rows':len(raw),'class_unique':count,'class_rows':balanced,'sampling_multiplier':{c:balanced[c]/count[c] for c in mapping},'cache_fields':list(meta[split]),'annotation_columns':2,'annotation_SHA256':h}
 eye_tokens=0
 for id_,label in unique.items():
  cfp,oct_=id_.split(',');eye=re.search(r'-(l|r)$',Path(cfp).stem,re.I);token=eye.group(1).lower() if eye else ''
  eye_tokens+=bool(token)
  records.append({'split':split,'record_id':id_,'class':label,'cfp_image_id':cfp,'oct_image_id':oct_,'filename_eye_token_NOT_verified_laterality':token,
   'patient_id':'','eye_id_or_verified_laterality':'','visit_or_exam_id':'','exam_date_or_order':'','provider_pair_id':'',
   'image_pair_paths_present':True,'official_same_visit_pairing_verified':False,'reliable_identity_mapping_found':False})
 for field,n,level in [('record_id',len(unique),'record identifier only'),('image_pair_paths',len(unique),'paths only; not verified same visit'),('filename_eye_token',eye_tokens,'unverified naming clue'),('patient_id',0,'missing'),('verified_eye_id_or_laterality',0,'missing'),('visit_or_exam_id',0,'missing'),('exam_date_or_order',0,'missing'),('provider_pair_id',0,'missing')]:coverage.append({'split':split,'field':field,'records_total':len(unique),'present_or_observed':n,'missing_or_unverified':len(unique)-n,'evidence_level':level})
assert not splits['train']&splits['val']
assert all(not {s.split(',')[j] for s in splits['train']}&{s.split(',')[j] for s in splits['val']} for j in [0,1])
files.append({'path':str(meta_path),'role':'train_val_cache_metadata','sha256':READS[str(meta_path)],'read':'train/val ids labels rowhash only'})
result={'state':'metadata_audit_completed','time':datetime.now().astimezone().isoformat(),'side':SIDE,'actual_project_root':str(ROOT),'summary':summary,
 'trusted_patient_mapping_found':False,'patient_independence':'患者级独立性无法核实；现有证据不足以确认存在或不存在患者泄漏。',
 'patient_eye_visit_crosscheck':'not_performed_no_trusted_mapping','official_named_metadata_directories_found':found,'candidate_inventory':candidate_headers,
 'primary_files_read':files,'document_identity_hits':hits,'pair_and_single_image_path_overlap':0,
 'patient_dates_missing':True,'no_Test':True,'no_images_enumerated':True,'no_model_execution':True,'no_training':True,'read_SHA_manifest':READS,
 'limits':'Pruned model/image/test trees; derived experiment audit JSON is not provider identity metadata. No new filename-to-patient inference.'}
save(SIDE+'_audit.json',result);csvsave(SIDE+'_identity_coverage.csv',coverage);csvsave(SIDE+'_record_identity_missing.csv',records)
print(json.dumps({'state':result['state'],'side':SIDE,'trusted_mapping':False,'official_directories':found,'summary':summary,'candidate_count':len(candidate_headers)},ensure_ascii=False))
