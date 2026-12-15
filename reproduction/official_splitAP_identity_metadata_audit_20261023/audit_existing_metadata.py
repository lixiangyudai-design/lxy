"""Read only named annotations/docs and inspect known locations; never read images/Test."""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone, timedelta
from collections import Counter

PROJECT = Path(r'C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016')
RAW = Path(r'D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd')
OUT = Path(__file__).resolve().parent
sources = []

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_source(path, role):
    data = path.read_bytes()
    sources.append(dict(path=str(path), role=role, SHA256=hashlib.sha256(data).hexdigest(), status='READ'))
    return data.decode('utf-8-sig')

def write_csv(name, rows, fields=None):
    with (OUT/name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def write_json(name, data):
    with (OUT/name).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

timestamp = datetime.now(timezone(timedelta(hours=8))).isoformat()
settings = json.loads(read_source(PROJECT/'reproduction/settings.json', 'actual_dataset_configuration'))
prior = PROJECT/'reproduction/mmc_amd_raw_dataset_structure_audit_20261023'
prior_structure = json.loads(read_source(prior/'结构与元数据检查结果.json', 'prior_restricted_raw_structure_audit'))
prior_coverage = read_source(prior/'训练验证图像引用与ID清单一致性.csv', 'prior_global_catalogue_match_results_not_patient_mapping')
docroot = PROJECT/'reproduction/demo_patient_independence_followup_20261023'
official_doc = read_source(docroot/'official_README_data_metadata_excerpt.md', 'official_public_documentation_snapshot')
official_source = json.loads(read_source(docroot/'official_document_source.json', 'documentation_provenance'))
read_source(docroot/'raw_scope_and_line_counts.json', 'previously_recorded_search_locations')

# No recursion, no archive opening, no test directory selection or identity list reads.
bases = [RAW, RAW.parent, RAW.parent.parent, PROJECT/'datasplit']
checked = []
for base in bases:
    checked.append(dict(path=str(base), kind='known_parent', exists=base.is_dir(), action='directory_names_only'))
    for split in ('train', 'val'):
        candidate = base/f'mmc-amd-splitAP-{split}'
        checked.append(dict(path=str(candidate), kind=f'official_expected_{split}', exists=candidate.is_dir(), action='existence_only'))
assert not any(r['exists'] for r in checked if r['kind'].startswith('official_expected_')), 'Resources appeared: inspect authorized train/val metadata before making a conclusion.'
write_csv('checked_locations.csv', checked)

# Record presence only: global lists may mix splits, so do not open or hash them.
global_presence = []
for level in ('ImageSets','EyeSets','SubjectSets'):
    for modality in ('cfp','oct'):
        path = RAW/level/f'{modality}.txt'
        global_presence.append(dict(path=str(path), exists=path.is_file(), content_read=False, SHA256='NOT_READ_MIXED_SPLIT_CATALOGUE'))
write_csv('global_catalogue_presence_only.csv', global_presence)

records = []
counts = {}
for split, rel in [('train','datasplit/mmc-amd_train_balance/anno.txt'),('val','datasplit/mmc-amd_val/anno.txt')]:
    path = PROJECT/rel
    text = read_source(path, f'formal_{split}_annotation')
    unique = {}
    rows = 0
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        paths, label = line.rsplit('\t',1)
        cfp, octs = paths.split(',',1)
        rows += 1
        if paths not in unique:
            unique[paths] = dict(label=label, first_line=line_no, occurrences=0, cfp=cfp, octs=octs)
        assert unique[paths]['label'] == label
        unique[paths]['occurrences'] += 1
    counts[split] = dict(annotation_rows=rows, unique_records=len(unique), class_counts=dict(Counter(x['label'] for x in unique.values())))
    for index, (key, value) in enumerate(unique.items(),1):
        records.append(dict(
            ei_split=split, audit_record_key=f'{split}:{index:04d}',
            key_definition='audit row index, not clinical identity',
            original_annotation_record=key, original_cfp_paths=value['cfp'], original_oct_paths=value['octs'],
            true_class=value['label'], annotation_source=str(path), annotation_first_line=value['first_line'],
            balanced_occurrences=value['occurrences'], official_splitAP_source='UNKNOWN',
            official_image_id='UNKNOWN', official_eye_id='UNKNOWN', official_patient_id='UNKNOWN',
            official_visit_or_exam_id='UNKNOWN', conversion_rule='NOT_APPLIED_OFFICIAL_SPLITAP_SOURCE_MISSING',
            match_source='NONE', match_status='UNKNOWN_SPLITAP_TRAINVAL_METADATA_MISSING'))
assert counts['train']['unique_records'] == 610 and counts['val']['unique_records'] == 79
assert counts['train']['class_counts']['dry_amd'] == 19
write_csv('record_eye_patient_mapping.csv', records)
overlap = [dict(association=x, analysis_status='NOT_PERFORMED_NO_TRUSTWORTHY_MAPPING', overlap_count='UNKNOWN',
    evidence='splitAP train/val identity metadata and official record crosswalk unavailable in checked locations')
    for x in ['patient_train_val','same_patient_bilateral_eyes_train_val','same_eye_repeat_exam_train_val']]
write_csv('train_val_patient_overlap.csv', overlap)

summary = dict(
    generated_at=timestamp, actual_dataset_root=str(RAW), configured_image_root=settings.get('image_root','UNKNOWN'),
    official_repository='https://github.com/li-xirong/mmc-amd',
    splitAP_train_val_resources_found=False, search_scope='Known dataset root, two recorded ancestors, configured project datasplit only; no recursion',
    formal_record_counts=counts,
    train=dict(total_unique_records=610, trusted_patient_linked_records=0, coverage_percent=0, observed_linked_patient_ids=0, actual_distinct_patients='UNKNOWN'),
    val=dict(total_unique_records=79, trusted_patient_linked_records=0, coverage_percent=0, observed_linked_patient_ids=0, actual_distinct_patients='UNKNOWN'),
    actual_distinct_patients_union='UNKNOWN', train_val_patient_overlap='UNKNOWN', bilateral_overlap='UNKNOWN', repeat_exam_overlap='UNKNOWN',
    current_EI_is_official_splitAP_subset='UNKNOWN',
    stop_reason='No existing official splitAP-train/val identity resources in authorized known locations; no mapping or overlap analysis attempted',
    archive_downloads=0, archive_expansions=0, image_reads=0, test_data_reads=0, training_runs=0, inference_runs=0,
    global_catalogues='Presence only, not opened or hashed; historical catalogue comparison cited separately; no identity inference from global lists',
    verification=dict(mapping_rows=len(records), all_patient_ids_unknown=all(r['official_patient_id']=='UNKNOWN' for r in records),
        source_audit='Missing split-specific sources explicitly recorded; global lists not represented as splitAP',
        logic_audit='0 linked records is coverage failure, not zero patients or zero overlap',
        uncertainty_audit='Cannot determine existence or absence of leakage; unmatched records not labeled Test'))
write_json('mapping_coverage_summary.json', summary)

report = f'''# 官方 splitAP 身份元数据可用性审计

核查时间：{timestamp}

## 结论与停止点

**本轮未能利用已有资源解决患者级独立性问题。** 在指定数据根目录及此前记录的位置，没有找到现成的 `mmc-amd-splitAP-train`、`mmc-amd-splitAP-val` 目录。按任务要求，在资源缺口处停止；未下载、展开完整数据包，也未尝试按文件名推断身份。

| 问题 | 本轮可核实结果 |
|---|---|
| 610 条唯一训练记录可信患者关联覆盖 | **0/610**；身份字段全部 UNKNOWN |
| 79 条验证记录可信患者关联覆盖 | **0/79**；身份字段全部 UNKNOWN |
| 成功关联记录中观察到的不同患者 ID | 0 个；因没有成功关联，不代表实际患者数为 0 |
| 训练、验证及合并后的实际患者数 | UNKNOWN |
| 当前 train/val 是否有同患者交叉 | UNKNOWN，不能报告“0 交叉” |
| 同患者双眼是否跨集合 | UNKNOWN |
| 同眼重复检查是否跨集合 | UNKNOWN；还缺检查标识与日期/顺序 |
| 当前 EI 是否为官方 splitAP 划分的子集 | 无法证实；集合归属及官方交叉表缺失 |

**患者级独立性无法核实；现有证据不足以确认存在或不存在患者泄漏。**

## 资源与检查范围

真实数据根目录：`{RAW}`。配置的图像根目录与此位置的 `ImageData` 一致。仅检查根目录及已记录的两个上级目录、当前项目 `datasplit` 的直接目录信息和 train/val 预期路径是否存在；完整逐项记录见 `checked_locations.csv`。没有递归扫描项目、展开历史归档或读取原始图像。本结论限于这些已授权位置，不代表计算机所有位置均不存在该资源。

原始根目录有 `ImageSets`、`EyeSets`、`SubjectSets` 全局目录及 `ImageData`。全局目录的存在不能替代 splitAP-train/val 的集合归属证据；单列清单也不是图像—眼睛—患者交叉表。本轮只检查这些全局文件是否存在，不打开或哈希可能混合集合的身份清单。

[官方 README](https://github.com/li-xirong/mmc-amd) 将 splitAP 描述为患者级、患者零交叉划分，并列出各划分 ImageSets、EyeSets、SubjectSets 的目录结构。这是官方划分的设计说明，**不是当前 EI train/val 的身份验证结果**。本轮复用已保存的公开文档摘录及来源记录；未访问其 Google Drive 数据包。文档与来源文件哈希列入清单。

## 正式记录核对

| 集合 | 标注行数 | 唯一记录数 | no_amd | dry_amd | pcv | wet_amd |
|---|---:|---:|---:|---:|---:|---:|
| train_balance | 1168 | 610 | 155 | 19 | 144 | 292 |
| val | 79 | 79 | 20 | 20 | 20 | 19 |

唯一记录以标注中完整 CFP/OCT 路径组去重，保留原行号、类别及重复次数；不是患者去重。dry 的 19 条唯一训练记录经平衡重复成为 292 行，不增加独立病例。`record_eye_patient_mapping.csv` 共 689 行，所有关联状态明确为 UNKNOWN。`audit_record_key` 只是审计行索引，不是患者或眼睛 ID。

此前原始目录审计记录：当前 CFP/OCT 图像 ID 可在全局 ImageSets 中找到；官方字符串眼键与全局 EyeSets 的原样匹配为 0。此处只引用已有核验 CSV，没有重复解析目录或试图额外删前缀匹配。图像在全局清单中出现，不能证明其 splitAP 归属，也不能证明患者关联。不得将三个长度不同的清单按行拼接。

## 关联与交叉检查为什么未执行

缺少 splitAP-train/val 身份源，无法验证当前记录向官方图像、眼睛、患者标识转换的适用规则。本轮没有应用任何标识转换；每条原始 CFP/OCT 路径均保留，官方标识、来源与匹配状态为 UNKNOWN。未匹配记录**没有被推断为 Test**。

`train_val_patient_overlap.csv` 用三条“未执行／UNKNOWN”状态记录说明患者、双眼、重复检查交叉检查均未具备输入，不能把空冲突清单误读为没有交叉。

## 需要补齐的最小资源

1. 数据提供者单独提供 **非 Test** 的官方 splitAP-train、splitAP-val 身份元数据：ImageSets、EyeSets、SubjectSets 及版本说明；不需要包含 Test 的完整压缩包。
2. 可由官方源码或说明证实的图像记录→眼 ID→稳定去标识化患者 ID 的交叉表/转换规则。取得三套 ID 清单后仍须核实关联规则，不能保证仅有清单就能完成映射。
3. 当前 EI 的一 CFP／多 OCT 记录与上述 splitAP 的来源和集合对应依据；无法覆盖的记录保持 UNKNOWN。
4. 如需判断重复检查，还需去标识化 visit_id/exam_id、眼别、检查日期或相对顺序及 CFP/OCT 同次检查配对依据。不需要姓名等直接身份信息。

资料补齐后方可在非 Test 范围检查覆盖率与患者交叉。现有图像级探索结果可保留，但不足以支持患者级独立泛化主张。暂停以此为依据开展类别专属融合训练或作出独立泛化改善结论；本轮不创建后续任务。

## 串行自审与保护

- 信源：实际配置、正式 train/val 标注、既有受限原始结构审计和官方文档来源均记录 SHA256；未将官方说明当作当前划分证明。
- 逻辑：689 条记录与 610/79 唯一数一致；0 是已核实关联覆盖数，实际患者总数和交叉数仍 UNKNOWN。
- 未证实信息：不猜测患者、不补造转换规则、不判断未匹配记录属于 Test、不把缺元数据等同于存在泄漏。
- 未训练、未推理、未拟合、未读取 Test 数据或身份清单、未读取图像、未修改历史源文件。审计结束后停止。
'''
with (OUT/'official_split_metadata_audit.md').open('x', encoding='utf-8') as f:
    f.write(report)

# Verify every read source is unchanged after writing new outputs.
for item in sources:
    assert digest(Path(item['path'])) == item['SHA256']
write_json('execution_log.json', dict(timestamp=timestamp,
    command='D:/python/python.exe -X utf8 reproduction/official_splitAP_identity_metadata_audit_20261023/audit_existing_metadata.py',
    operations='Read explicitly named configuration, formal train/val annotations, prior restricted audits and public documentation snapshots; direct path existence checks; no global identity catalogue contents opened or hashed',
    sources_unchanged=True, safety_counts=summary['verification'], outcome='STOPPED_MISSING_SPLITAP_TRAINVAL_METADATA'))
sources.append(dict(path=str(Path(__file__).resolve()), role='new_audit_script', SHA256=digest(Path(__file__)), status='NEW_ARTIFACT'))
for path in sorted(OUT.iterdir()):
    if path.is_file() and path.name not in ['source_SHA256.csv','audit_existing_metadata.py']:
        sources.append(dict(path=str(path), role='new_audit_artifact', SHA256=digest(path), status='NEW_ARTIFACT'))
write_csv('source_SHA256.csv', sources)
print(json.dumps(dict(output=str(OUT), mapped_train=0, total_train=610, mapped_val=0, total_val=79,
    actual_patient_counts='UNKNOWN', patient_overlap='UNKNOWN', status='STOPPED_MISSING_SPLITAP_TRAINVAL_METADATA', historical_sources_unchanged=True),ensure_ascii=False))
