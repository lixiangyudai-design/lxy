"""Inspect discovered global ID catalogues; never infer patient IDs from filenames."""
from pathlib import Path
import json,hashlib,csv,urllib.request
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
settings=json.loads((ROOT/'reproduction/settings.json').read_text(encoding='utf8'));raw=Path(settings['image_root']).parent
inventory=[]
for sub,kind in [('SubjectSets','subject_ID_catalogue'),('EyeSets','eye_ID_catalogue'),('ImageSets','image_ID_catalogue')]:
 for modality in ['cfp','oct']:
  path=raw/sub/(modality+'.txt');lines=path.read_text().splitlines();columns=sorted(set(len(x.split()) for x in lines if x.strip()))
  inventory.append({'path':str(path),'sha256':sha(path),'modality':modality,'kind':kind,'rows':len(lines),'columns_per_nonempty_line':str(columns),
   'explicit_image_to_subject_columns':False,'split_assignment_columns':False,'visit_or_date_columns':False,
   'result':'single-column global ID list; not row-aligned multi-column mapping','record_level_patient_mapping_confirmed':False})
# Catalogue sizes differ; do not zip Image/Eye/Subject rows or strip filenames to join.
assert all(x['columns_per_nonempty_line']=='[1]' for x in inventory)
sources=[]
for name,url in [('official_data_utils.py','https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/utils.py'),('official_DataOrganizer.py','https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/DataOrganizer.py')]:
 data=urllib.request.urlopen(url,timeout=25).read()
 with (P/name).open('xb') as f:f.write(data)
 sources.append({'url':url,'saved_file':name,'sha256':hashlib.sha256(data).hexdigest(),'role':'documentation code only, not executed'})
url='https://raw.githubusercontent.com/li-xirong/mmc-amd/main/notebooks/count_data.ipynb';data=urllib.request.urlopen(url,timeout=25).read();notebook=json.loads(data)
code=[''.join(c.get('source',[])) for c in notebook.get('cells',[]) if c.get('cell_type')=='code']
selected=[s for s in code if any(w in s.lower() for w in ['subject','get_eyeid','eyesets'])]
with (P/'official_patient_audit_code_excerpt.txt').open('x',encoding='utf8') as f:f.write('\n\n'.join(selected))
sources.append({'url':url,'full_document_sha256':hashlib.sha256(data).hexdigest(),'saved_file':'official_patient_audit_code_excerpt.txt','scope':'code cells only; notebook outputs not inspected or exported; no dataset files referenced by cells executed'})
mapping=json.loads((ROOT/'datasplit/mapping_mmc-amd.json').read_text());counts={}
for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
 path=ROOT/'datasplit'/folder/'anno.txt';rows={l.split('\t')[0] for l in path.read_text().splitlines()};match=0
 for row in rows:
  cfp,oct_=row.split(',')
  # Official get_eyeid string expression, documented and never called patient_id.
  key=lambda name:Path(name).name[2:-4].split('_')[0].replace('-trs','').replace('-ori','').replace('-flr','')
  match+=key(cfp)==key(oct_)
 counts[split]={'unique_records':len(rows),'official_code_string_pairing_key_equal':match,'same_patient_or_same_visit_confirmed':False,'annotation_sha256':sha(path)}
out={'state':'additional_raw_metadata_inspection_completed','raw_metadata_root':str(raw),'configured_root_exists':True,'inventory':inventory,
 'finding':'Patient and eye ID catalogues DO exist locally, correcting earlier project-only search scope. No verified image/record-to-subject/eye/visit crosswalk or currentEI split-assignment mapping obtained.',
 'no_row_alignment_inference':True,'no_filename_to_patient_inference':True,'no_Test_collection_access':True,'no_image_directory_enumeration':True,
 'global_ID_catalogue_scope':'Aggregate schema/rowcounts and hashes only; no non-train/val image records associated or exported. No Test annotations, images, features or predictions accessed.',
 'pairing_key_checks':counts,'official_code_sources':sources,'patient_crosscheck_performed':False}
with (P/'raw_metadata_inspection.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
with (P/'raw_metadata_files.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(inventory[0]));w.writeheader();w.writerows(inventory)
print(json.dumps({'finding':out['finding'],'inventory':inventory,'pairing':counts},ensure_ascii=False,indent=2))
