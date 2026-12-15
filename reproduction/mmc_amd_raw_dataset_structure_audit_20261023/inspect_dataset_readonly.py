"""Read metadata and train/val annotations only; never enumerate/read ImageData or Test assets."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import json,csv,hashlib,urllib.request,re

OUT=Path(__file__).resolve().parent
PROJECT=OUT.parents[1]
INPUTS=[]
def sha(data):return hashlib.sha256(data).hexdigest()
def read(path,role):
    path=Path(path);data=path.read_bytes()
    INPUTS.append(dict(path=str(path),sha256=sha(data),bytes=len(data),role=role))
    return data
def write(name,text):
    with (OUT/name).open('x',encoding='utf8') as f:f.write(text)
def js(name,data):write(name,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def cs(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

read(__file__,'audit_script')
provided=Path(r'D:/桌面文件/复现实验/数据集/mmc-amd-images')
child=provided/'mmc-amd'
paths=[dict(path=str(p),exists=p.exists(),is_directory=p.is_dir(),resolved=str(p.resolve())) for p in [provided,child]]
assert provided.is_dir(),'Provided data container missing'
root=child if child.is_dir() and (child/'ImageData').is_dir() else provided
assert (root/'ImageData').is_dir(),'Dataset root must be established from actual structure'
tree=[];metadata=[];excluded=[]
def walk_metadata(p,depth=0):
    for item in sorted(p.iterdir(),key=lambda q:q.name):
        if 'test' in item.name.lower():
            excluded.append(dict(path=str(item),reason='Test-named path excluded before descent/read'));continue
        entry=dict(path=str(item),relative=str(item.relative_to(provided)),type='directory' if item.is_dir() else 'file',symlink=item.is_symlink())
        if item.name.lower()=='imagedata':
            entry['inspection']='existence only; never descended or enumerated';tree.append(entry);continue
        tree.append(entry)
        if item.is_symlink():continue
        if item.is_dir():walk_metadata(item,depth+1)
        elif item.suffix.lower() in ['.txt','.csv','.tsv','.json','.md','.yaml','.yml','.xml','.xlsx','.xls']:
            metadata.append(item)
walk_metadata(provided)
catalogues=[]
for path in metadata:
    data=read(path,'raw_metadata_only');text=data.decode('utf-8-sig');lines=text.splitlines();nonempty=[x.strip() for x in lines if x.strip()]
    expected={'SubjectSets':'patient_ID_catalogue','EyeSets':'eye_ID_catalogue','ImageSets':'image_ID_catalogue'}.get(path.parent.name,'other_metadata')
    # No join across catalogues, no numeric or laterality-to-patient conversion.
    catalogues.append(dict(path=str(path),relative=str(path.relative_to(root)),role=expected,
        sha256=sha(data),bytes=len(data),text_lines=len(lines),nonempty_rows=len(nonempty),unique_nonempty_rows=len(set(nonempty)),
        duplicate_rows=len(nonempty)-len(set(nonempty)),blank_lines=len(lines)-len(nonempty),
        columns_per_nonempty_line=','.join(map(str,sorted({len(x.split()) for x in nonempty}))),
        explicit_header=bool(nonempty and nonempty[0].lower() in ['patient_id','subject_id','eye_id','image_id']),
        explicit_record_patient_eye_visit_crosswalk=False))
assert len(catalogues)==6 and all(x['columns_per_nonempty_line']=='1' for x in catalogues)
cs('原始元数据文件与格式.csv',catalogues)

mapping=json.loads(read(PROJECT/'datasplit/mapping_mmc-amd.json','train_val_class_mapping'))
dataset_code=read(PROJECT/'data/dataset.py','local_loader_source_not_executed').decode('utf8')
settings=json.loads(read(PROJECT/'reproduction/settings.json','configured_data_root'))
summaries={};distributions=[];records={};paircheck={}
def eye_key(path):
    # Exact public get_eyeid expression; documents a code pairing key, NEVER a patient identity.
    return Path(path).name[2:-4].split('_')[0].replace('-trs','').replace('-ori','').replace('-flr','')
for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
    path=PROJECT/'datasplit'/folder/'anno.txt';data=read(path,'formal_'+split+'_annotations')
    rows=[x.split('\t') for x in data.decode('utf8').splitlines() if x.strip()];unique={}
    for row in rows:
        assert len(row)==2 and row[1] in mapping
        rid,label=row;assert rid not in unique or unique[rid]==label;unique[rid]=label
        assert len(rid.split(','))==2
    records[split]=unique
    paired=0;oct_mult=Counter();all_cfp=set();all_oct=set();selected_oct=set()
    for rid,label in unique.items():
        a,b=rid.split(',');aa=a.split(' ');bb=b.split(' ')
        assert all(aa) and all(bb)
        all_cfp.update(aa);all_oct.update(bb);selected_oct.add(sorted(bb)[0]);oct_mult[len(bb)]+=1
        paired+=all(eye_key(c)==eye_key(o) for c in aa for o in bb)
    for label in mapping:
        subset=[rid for rid,y in unique.items() if y==label]
        cfp={f for rid in subset for f in rid.split(',')[0].split(' ')}
        oct_={f for rid in subset for f in rid.split(',')[1].split(' ')}
        distributions.append(dict(split=split,class_name=label,class_index=mapping[label],annotation_rows=sum(y==label for _,y in rows),
            unique_records=len(subset),repeated_record_rows=sum(y==label for _,y in rows)-len(subset),
            unique_CFP_references=len(cfp),unique_OCT_references=len(oct_),patient_count='UNKNOWN'))
    summaries[split]=dict(path=str(path),sha256=sha(data),annotation_rows=len(rows),unique_records=len(unique),duplicate_record_rows=len(rows)-len(unique),
        unique_CFP_references=len(all_cfp),unique_OCT_references=len(all_oct),lexicographically_first_OCT_references=len(selected_oct),OCT_per_record_distribution=dict(oct_mult))
    paircheck[split]=dict(records=len(unique),all_CFP_OCT_candidates_same_official_string_key=paired,patient_or_visit_relation_confirmed=False)
cs('正式训练验证类别分布.csv',distributions)

sources=[]
urls=[('mmc_data_README_excerpt.md','https://raw.githubusercontent.com/li-xirong/mmc-amd/main/README.md','mmc_readme'),
      ('EI_dataset_README_excerpt.md','https://raw.githubusercontent.com/ruc-aimc-lab/EI/main/README.md','ei_readme'),
      ('official_data_utils.py','https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/utils.py','source'),
      ('official_DataOrganizer.py','https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/DataOrganizer.py','source'),
      ('official_EI_train_anno.txt','https://raw.githubusercontent.com/ruc-aimc-lab/EI/main/datasplit/mmc-amd_train_balance/anno.txt','train'),
      ('official_EI_val_anno.txt','https://raw.githubusercontent.com/ruc-aimc-lab/EI/main/datasplit/mmc-amd_val/anno.txt','val')]
for name,url,role in urls:
    try:
        data=urllib.request.urlopen(url,timeout=30).read();text=data.decode('utf-8-sig');saved=data
        if role=='mmc_readme':saved=text[text.index('## Data'):text.index('## Model')].encode('utf8')
        elif role=='ei_readme':saved=text[text.index('## Datasets'):text.index('## Usage')].encode('utf8')
        with (OUT/name).open('xb') as f:f.write(saved)
        item=dict(url=url,role=role,download_success=True,source_sha256=sha(data),saved_file=name,saved_sha256=sha(saved))
        if role in ['train','val']:
            local=read(Path(summaries[role]['path']),'formal_'+role+'_annotation_comparison')
            item['local_exact_bytes_equal']=local==data
            localrows={x.strip() for x in local.decode('utf8').splitlines() if x.strip()}
            publicrows={x.strip() for x in text.splitlines() if x.strip()}
            item['local_unique_record_label_rows_equal']=localrows==publicrows
        sources.append(item)
    except Exception as ex:
        sources.append(dict(url=url,role=role,download_success=False,error_type=type(ex).__name__,error=str(ex)))
overlap={}
for k in ['record','cfp','oct']:
    sets=[]
    for split in ['train','val']:
        if k=='record':s=set(records[split])
        else:s={f for rid in records[split] for f in rid.split(',')[0 if k=='cfp' else 1].split(' ')}
        sets.append(s)
    overlap[k+'_cross_split_exact_reference_overlap']=len(sets[0]&sets[1])
result=dict(time=datetime.now().astimezone().isoformat(),requested_path_checks=paths,actual_container=str(provided),actual_dataset_root=str(root),
    configured_image_root=settings['image_root'],configured_root_matches=(Path(settings['image_root']).resolve()==(root/'ImageData').resolve()),
    structure=tree,excluded_paths=excluded,raw_metadata_inventory=catalogues,annotation_summaries=summaries,pairing_key_check=paircheck,
    exact_reference_overlap=overlap,official_sources=sources,trusted_record_patient_mapping_found=False,
    patient_independence='患者级独立性无法核实；现有证据不足以确认存在或不存在患者泄漏。',
    no_Test_assets=True,no_image_contents_read=True,no_ImageData_enumeration=True,no_model_execution=True,no_server_connection=True)
js('结构与元数据检查结果.json',result)
cs('输入文件SHA256.csv',INPUTS)
print(json.dumps({'root':str(root),'metadata_files':len(catalogues),'annotations':summaries,'pairing':paircheck,
    'official_train_val_comparison':[x for x in sources if x['role'] in ['train','val']]},ensure_ascii=False,indent=2))
