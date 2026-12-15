"""Build metadata-only deliverables. Creates new files exclusively; no model imports."""
from pathlib import Path
from datetime import datetime
import json, csv, hashlib

P = Path(__file__).resolve().parent
ROOT = P.parents[1]
STAMP = datetime.now().astimezone().isoformat()
READS = {}

def sha(p):
    p = Path(p)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    READS[str(p)] = h
    return h

def load(name):
    sha(P/name)
    return json.loads((P/name).read_text(encoding='utf8'))

def write(name, text):
    with (P/name).open('x', encoding='utf8') as f:
        f.write(text)

def js(name, data):
    write(name, json.dumps(data, ensure_ascii=False, indent=2)+'\n')

def cs(name, rows):
    with (P/name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

sha(__file__)
L = load('local_audit.json'); S = load('server_audit.json')
R = load('raw_metadata_inspection.json'); Q = load('raw_scope_and_line_counts.json')
D = load('official_document_source.json')
assert L['summary'] == S['summary']
assert L['pair_and_single_image_path_overlap'] == S['pair_and_single_image_path_overlap'] == 0
for path, expected in L['read_SHA_manifest'].items():
    assert sha(path) == expected, path
for item in R['inventory']:
    assert sha(item['path']) == item['sha256']

inventory = []
for side, data in [('local',L),('server',S)]:
    for path, h in data['read_SHA_manifest'].items():
        inventory.append(dict(side=side,path=path,sha256=h,content_read=True,
            role='train_val_annotation_or_cache_metadata' if ('anno.txt' in path or 'metadata.pt' in path) else 'audit_code_or_project_source_or_config',
            usable_patient_crosswalk=False,limitation='No verified record-to-patient/eye/visit fields'))
    for x in data['candidate_inventory']:
        inventory.append(dict(side=side,path=x['path'],sha256='',content_read=False,
            role='name_only_candidate',usable_patient_crosswalk=False,
            limitation='Not treated as provider mapping; experiment/archive bookkeeping content not read'))
for x in R['inventory']:
    inventory.append(dict(side='local_raw_data',path=x['path'],sha256=x['sha256'],content_read=True,
        role=x['kind'],usable_patient_crosswalk=False,
        limitation='Global single-column ID catalogue; no verified per-record crosswalk or current split assignment'))
for x in R['official_code_sources']:
    f=P/x['saved_file']; h=sha(f)
    inventory.append(dict(side='official_public_document',path=x['url'],sha256=x.get('full_document_sha256',x.get('sha256','')),
        content_read=True,role='source_document_only_not_executed',usable_patient_crosswalk=False,
        limitation='Saved excerpt hash '+h+'; no dataset collection executed/read'))
inventory.append(dict(side='official_public_document',path=D['url'],sha256=D['full_document_read_SHA256'],
    content_read=True,role='data_organization_document',usable_patient_crosswalk=False,
    limitation='splitAP statement is not current EI split verification'))
cs('可用元数据及检索候选清单.csv', inventory)

coverage=[]
fields=[('record_id',True,'610/79记录及模态路径与缓存一致'),
        ('patient_id',False,'SubjectSets全局列表存在；缺少到正式记录的经核实关联'),
        ('verified_eye_id_or_laterality',False,'EyeSets全局列表存在；命名线索不计入身份覆盖'),
        ('visit_or_exam_id',False,'未获得检查标识'),
        ('exam_date_or_order',False,'未获得日期或相对顺序'),
        ('provider_same_visit_pair_id',False,'有CFP/OCT路径对；无提供者确认的同次检查标识')]
for split in ['train','val']:
    n=L['summary'][split]['unique_records']
    for field, present, note in fields:
        coverage.append(dict(split=split,field=field,unique_records=n,verified_record_linkage=n if present else 0,
            missing_or_unverified=0 if present else n,interpretation=note))
cs('训练验证身份字段覆盖情况.csv',coverage)
status=[dict(level='patient',status='NOT_PERFORMED',overlap_count='UNKNOWN',reason='No verified record-to-patient mapping'),
        dict(level='same_patient_left_right_eyes',status='NOT_PERFORMED',overlap_count='UNKNOWN',reason='No verified patient and eye relationship'),
        dict(level='same_eye_repeat_visit',status='NOT_PERFORMED',overlap_count='UNKNOWN',reason='No verified eye/visit/date mapping'),
        dict(level='record_pair_ID',status='CHECKED',overlap_count='0',reason='Record-level only; not patient independence'),
        dict(level='CFP_path',status='CHECKED',overlap_count='0',reason='Path-level only; not patient independence'),
        dict(level='OCT_path',status='CHECKED',overlap_count='0',reason='Path-level only; not patient independence')]
cs('交叉核查可执行性状态.csv',status)
missing=[
 ('record_to_patient','SubjectSets/cfp.txt和oct.txt','缺少正式记录/图像ID到稳定patient_id的经核实映射','不能计算患者交叉'),
 ('record_to_eye_and_patient','EyeSets/cfp.txt和oct.txt','缺少eye_id所属patient_id及L/R/未知语义','不能核查双眼跨集'),
 ('eye_to_visit','未获得','缺少visit_id/exam_id及其与eye_id的关系','不能核查同眼重复检查'),
 ('exam_date_or_order','未获得','缺少检查日期或患者内相对次序','不能识别重复访问/时间关系'),
 ('pair_provenance','正式anno.txt中有CFP/OCT路径对','缺少提供者同眼/同次检查配对定义及多OCT规则','字符串配对一致不等于同次检查'),
 ('current_EI_split_provenance','公开splitAP规则说明存在','缺少当前EI划分与splitAP的对应及患者分组生成记录','不能把splitAP零患者交叉陈述移植到EI'),
 ('catalogue_dictionary_version','六个全局单列列表','缺少字段字典、版本和列表间关联说明；ImageSets行数与公开图像数不同','不能直接把token数视作患者/图像临床计数')]
cs('元数据缺失项清单.csv',[dict(item=a,existing_evidence=b,missing=c,impact=d) for a,b,c,d in missing])

write('向数据提供者索取的最小元数据清单.md', '''# MMC-AMD（EI当前训练/验证记录）元数据需求

目的：核查现有610条唯一训练记录、79条验证记录的患者、双眼及重复检查关系。请提供去标识化映射，不需要姓名、身份证号、详细住址等直接身份信息。

| 最小字段 | 用途及要求 |
| --- | --- |
| record_id，或CFP/OCT图像ID | 将下列字段准确关联到当前正式记录；请确认ID版本、规范化规则及一对多关系 |
| 稳定的去标识化patient_id | 同一患者的所有模态、双眼和多次检查保持相同ID |
| eye_id及laterality | eye_id所属patient_id；L/R/未知的明确编码，不能只依靠文件名猜测 |
| visit_id或exam_id | 区分同一眼睛的重复检查，并说明同次检查的范围 |
| 检查日期或相对检查顺序 | 可使用去标识化日期或患者内相对序号，须能识别重复访问 |
| CFP/OCT配对标识及规则 | 是否同一患者、同眼、同次检查；一张CFP对应多张OCT时如何配对/取样 |
| 数据集划分规则与版本 | 当前EI训练/验证如何生成、是否按患者分组，与splitAP有何对应；可提供一般划分规则，无需本轮提供或开放Test样本/标签 |

本地已找到全局SubjectSets、EyeSets、ImageSets单列清单。请补充它们与图像、当前EI记录及正式train/val划分之间的可靠关联方式，不能把不等长列表按行拼接。请同时提供字段字典、缺失值解释、映射来源/版本、未覆盖记录及冲突处理记录。ImageSets的本地行数与公开图像数量不同，也请解释版本或条目定义。

如无法提供这些映射，本研究可保留图像记录级探索结果，但不能据此作出患者级独立泛化的强结论。先补齐证据，再决定是否开展新训练；本清单仅供研究者使用，未自动联系提供者。
''')

write('后续独立评价预注册式设计草案.md', '''# 后续独立评价设计草案（仅设计，未执行/未正式锁定实验配置）

## 1. 启动前提与决策门

取得提供者确认的record→patient→eye→visit映射、字段字典、版本及配对依据；明确610/79记录覆盖率和未知项。完成患者交叉、双眼跨集及同眼多次检查核查。患者身份有缺失/冲突的记录不得被默认为独立；需解决或预先定义排除规则及其选择偏倚影响。只有眼ID而无patient_id不足以排除双眼泄漏。日期缺失时，即便患者独立性已证实，也须分别保留重复访问/时间分析的证据缺口。

若发现跨集患者，先冻结本轮图像级探索结论，按患者重新分组并设计重训；不能仅删掉不利验证样本后沿用旧训练结果。若映射仍无法获得，在元数据请求这一步停止，不默认继续改DeMo。

## 2. 未参与反复开发的评价安排

优先由提供者建立未参与当前反复开发的新患者留出队列，锁定纳排标准、采集范围、类别定义、配对规则及数据版本；当前79例仍属于开发验证集，不是新的独立评价集。本轮不访问Test，也不决定开放现有Test。

若只能做训练内部患者级折外验证，必须按患者分组，所有双眼、模态和访问进入同一折；每折的EI、MSRA、DeMo及缓存生成模型均不能训练过相应留出患者。源预训练数据与该队列的可能重叠也需核查或披露。原EI/MSRA/DeMo旧检查点用过全部训练记录，不能直接给其中留出记录生成“独立”折外特征；每折需从合规起点重新训练相关阶段。第735步用当前79例筛选过，不能直接视为已通过独立验证的最终模型。

只有完成身份与协议确认后，才决定是否值得承担各折重训成本。若没有可形成独立训练/选择/评价的患者安排，应停止泛化验证。

## 3. 预先固定的比较对象与竞争性假设

| 对象 | 固定原则 | 回答的问题 |
| --- | --- | --- |
| D0：原始DeMo | 同一合规数据/特征起点，按预先锁定规则构建 | 原始门控参照 |
| D2：原始门控适配 | 仅原4个门控参数张量可训练；专家/BN/读出冻结 | 适配原门控是否有额外收益 |
| 全局固定三组权重参照 | 三组系数仅由训练患者数据确定；推理对所有样本恒定；不依赖当前样本 | 简单组偏好是否已足够解释改善 |
| EI＋MSRA参照 | 使用相同独立评价患者和指标 | 改善是否损害EI原有正确预测 |

D2与全局参照必须固定相同专家特征、BN和分类器，并明确原ATMoE的有效系数结构及固定权重替换位置。全局参照的参数化、归一化约束、训练目标、优化器、预算和初始化在新评价标签开放前写入独立协议。这里只定义对照，不实现代码或试权重。训练仅使用训练集；模型选择如需内层划分，必须为训练内部患者级划分。禁止在现有79例搜索全局权重、阈值或门控温度。

竞争性假设：H1动态门控有超出全局组偏好的价值；H2主要收益由静态组权重偏移解释；H3收益仅见于已反复使用的开发样本，独立患者中不稳定。保持其他组成与可用训练预算可比，披露模型容量与预算差别，不预设H1成立。

## 4. 训练、选择与评价隔离

在任何新实验前登记患者集合哈希、随机种子、优化器、学习率、预算、验证间隔、唯一主选择指标、平局规则、停止规则及缺失数据处理。所有模型使用相同类别顺序、样本纳排和训练信息；不能把不同检查点各自最优指标拼成一行。D2/全局参照的选择只用训练内部患者验证，不根据最终留出集调参或挑步数。旧735步仅作为历史开发记录。

本草案不指定新的学习率数值或启动命令；正式配置需在数据资格确认后、训练前锁定，并另行获得执行指令。本轮没有实现新的全局权重模块。

## 5. 指标与逐患者分析

统一single_label_metrics.py及Softmax概率口径计算mAP、mAUC；同一argmax预测计算Macro Precision/Recall/F1、Accuracy、mS2、混淆矩阵和四类召回。报告D2相对D0、全局参照和EI＋MSRA的逐样本纠错、新增错误、dry→wet及PCV→wet，并分别报告概率排序变化和预测类别变化。

主问题是动态门控相对固定组权重能否在独立患者中带来预先定义的实用分类收益，同时避免明显类别退化。正式注册时先确定主要终点及实用改善幅度，再据患者数、类别数和聚类结构评估可达精度/样本量；同一患者多条记录不得当作独立样本计算不确定性。可预设患者聚类置信区间及患者级汇总规则，避免人为挑选最有利眼或访问。小样本时强调区间与限制，不因开发筛选通过宣称统计显著。

现有69/79、mS2≥89.2649%、dry/PCV召回≥80%仅是当前79例的历史开发门槛。对不同规模的新队列不能照搬“69/79”或看完结果才设阈值；需在新数据评价前预定对应的实用改善、类别保护与停止条件。

## 6. 停止与报告

若身份映射不足以建立患者独立评价，停在数据准备阶段；若有效独立队列规模/类别覆盖不足，明确无法检验，不以反复划分追逐结果。若动态门控不优于固定权重、代价大于收益或明显伤害EI已有正确分类，应如实报告、停止当前路线，不自动追加预算或结构。独立验证成功也只支持相应数据范围内的效果；创新性仍需结构贡献、公开相关工作与受控消融支持，不能由模块改名或单次分数提升推导。
''')

rawtable='\n'.join('| '+Path(x['path']).parent.name+'/'+Path(x['path']).name+' | '+str(x['rows'])+' | 单列全局ID；无逐记录交叉表 |' for x in R['inventory'])
summarytable='\n'.join('| '+c+' | '+str(L['summary']['train']['class_unique'][c])+' | '+str(L['summary']['train']['class_rows'][c])+' | '+str(L['summary']['val']['class_unique'][c])+' |' for c in L['summary']['train']['class_unique'])
report=f'''# EI＋MSRA＋DeMo 数据独立性核查报告

生成时间：{STAMP}。性质：只读元数据审计与后续评价设计；当前主智能体串行执行。

## 1. 核心结论与本轮新发现

**本地找到SubjectSets、EyeSets、ImageSets全局单列ID清单，但没有获得可将正式610条唯一训练记录、79条验证记录完整关联到患者、眼别、检查的经核实映射。患者级独立性无法核实；现有证据不足以确认存在或不存在患者泄漏。**

这纠正了此前仅检查项目/服务器目录造成的搜索范围不足：“没有找到映射”不等于“本地没有任何患者元数据”。本轮扩展至settings.json实际指向的原始数据根目录，发现上述清单；所有旧报告、检查点及源码保持原样，纠正在本新目录追加。local_audit.json/server_audit.json保留首次项目范围扫描结果，必须与raw_metadata_inspection.json、raw_scope_and_line_counts.json合读。

## 2. 实际范围、来源与边界

- 本地项目：`{ROOT}`。
- 服务器已实际连接并完成元数据扫描：`{S['actual_project_root']}`。不是仅引用历史服务器报告。
- 原始本地数据：`{R['raw_metadata_root']}`，来自配置真实路径，目录确实存在。
- 正式train/val的anno.txt、类别映射、数据加载代码、配置及既有缓存metadata.pt已读；缓存只读ids、labels、row_sha256，未读特征张量或预测。
- 项目范围命名候选清单本地62项、服务器43项，详见可用元数据及检索候选清单.csv。实验派生报告、可能患者文件名、备份归档索引不是提供者身份映射，本轮未据其内容推断身份。特别未展开旧归档/清理清单，以免混入Test历史资产。原始数据父目录仅查看目录名，不展开图像或其他数据集/归档。
- 不枚举或读取Test图像、标签、特征、预测；未打开Test集合标注。未枚举ImageData、未读任何图像、未执行模型推理/反向传播/训练/参数更新。只读公开文档源码，未执行其数据遍历代码。
- 全局ID清单仅作结构、行数、去重数量与SHA统计；不把其中非train/val条目关联、导出成样本或探查其划分。官方notebook只查看相关代码单元，未查看输出或执行其中对Test的引用。
- 搜索结论只针对上述实际范围，不声称全电脑或提供者数据库中不存在映射。未下载数据档案、未联系提供者。

所有实际源文件读取及SHA见输入文件读取与SHA256.csv；命令和排除范围见执行命令与读取范围.md。新目录生成文件另有交付清单。服务器与本地注释、类别映射及metadata.pt哈希一致；本地和服务器环境配置哈希不同，分别记录，未假定两份配置逐字相同。

## 3. 元数据存在性与可信度

| 文件（本地原始数据根目录下） | 文本行数 | 可用证据 |
| --- | ---: | --- |
{rawtable}

六份均为非空单列且无重复token（详见行统计JSON）。这些数字是文件条目数，不直接当作本研究患者数、眼数或可用图像数。列表之间数量不同，不能按行zip。未找到显式image/record→patient→eye→visit多字段交叉表、日期或当前集合归属列。ImageSets的1094/1289行与公开说明图像数量存在差异，需提供者解释版本或条目定义，不能自作归因或据此改数据。

公开资料将ImageSets、EyeSets、SubjectSets分为图像、眼、患者ID，并单独说明splitAP为患者分组划分、EI为模态完整子集。该陈述支持进一步索取映射，不能证明当前EI划分等同splitAP。[官方数据说明](https://github.com/li-xirong/mmc-amd)

公开配对代码使用同一字符串眼键匹配。在本轮正式记录中，按该公开表达式检查，610/610训练记录、79/79验证记录的CFP/OCT键相等。这只证实命名配对惯例一致；本轮不把字符串当患者身份，不能证明同患者或同次检查。[官方配对代码](https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/DataOrganizer.py)、[键提取代码](https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/utils.py)

公开文档代码快照、来源URL和哈希已保存。其仓库为读取时main分支快照，不能自动等同本地数据版本；未发现可直接用于当前记录的经核实患者交叉表。

## 4. 正式记录核对与身份覆盖

| 字段或关系 | 训练610条 | 验证79条 | 解释 |
| --- | ---: | ---: | --- |
| 记录ID/两模态路径 | 610 | 79 | 记录级存在，与既有缓存一致 |
| 经核实record→patient_id | 0 | 0 | 全局患者列表存在，记录关联未核实 |
| 经核实record→eye_id/眼别 | 0 | 0 | 全局眼列表存在，所属患者/眼别语义未核实 |
| 经核实visit/exam_id | 0 | 0 | 未获得 |
| 检查日期/相对顺序 | 0 | 0 | 未获得 |
| 提供者同次检查配对标识 | 0 | 0 | 只有路径对/命名惯例 |

0表示本轮没有完成身份关联核实，不表示没有患者或已有映射显示无交叉。filename中的-l/-r线索仅为观测字符串：训练408条、验证51条有该样式，其余202/28条未见该样式；不能计入可靠眼别覆盖，更不能由命名主体/数字生成患者ID。

两集合的记录对ID、CFP路径、OCT路径交叉均为0；这是路径/记录核查，不能代替患者独立性。没有可信记录映射，因此患者、双眼及重复检查交叉核查**未执行，数量UNKNOWN**；不生成虚假的“患者交叉0例”表。交叉核查可执行性状态.csv区分了已完成的记录层核查和未执行的身份层核查；逐记录缺失表保留689条train/val关联占位及来源路径。

## 5. 类别与重复采样复核

| 类别 | 唯一训练记录 | 平衡后训练行 | 唯一验证记录 |
| --- | ---: | ---: | ---: |
{summarytable}

训练610条唯一记录平衡后1168行，其中dry 19条被重复为292行（约15.37倍）。这是重复采样而非新增病例；不能称19位患者，也不能据292行宣称292个独立dry病例。患者数、双眼/重复访问造成的有效独立样本量目前未知。79例验证已经反复参与开发选择，即便将来证实患者独立，也不会因此变成未参与开发的独立评价集。

## 6. 已证实、可能解释与不能判断

已证实：当前训练/验证记录和标签与缓存一致；路径级不交叉；全局Subject/Eye/Image ID清单本地存在；无法从已读资产得到可信逐记录患者/检查映射；dry记录重复采样事实成立。

合理解释/待核实线索：提供者可能持有原始交叉表或splitAP对应关系；字符串眼键可能反映官方配对惯例。两者都不是已核实的患者或同访视关系。

不能判断：当前患者交叉数、同患者双眼是否跨集、同眼重复检查是否跨集、每类独立患者数、配对是否同次检查，以及这些未知关系对D2数值的影响。不能确认有泄漏，也不能确认无泄漏；不能把指标不足归因于泄漏或缺元数据。

本轮不复跑D2、不重新核验模型指标。用户给出的D2与EI历史开发结果仅作为研究背景，未因本次元数据检查升级为独立泛化证据。

## 7. 后续决策与暂缓事项

先向提供者索取稳定去标识化patient_id、所属患者的eye_id/L/R、visit/exam_id、日期或相对顺序、CFP/OCT配对标识、当前划分规则，以及能与现有记录连接的image/record键。还需字段字典、版本、缺失说明及EI↔splitAP关系。详见最小元数据清单。

在证据补齐前，暂缓以提高这79例为目标的继续调门控、全局权重扫描、新结构训练及“已超过基线/患者级独立泛化/临床有效”的强主张。既有结果可如实保留为图像记录级开发探索；创新性不能由模块名称变化或单一验证分数推导。

预注册式设计草案固定未来D0、D2、训练集拟合的全局固定组三权重和EI参照，区分动态门控价值与简单静态偏好；前提是可靠映射及未参与开发的患者评价安排。旧全训练检查点不能直接给训练内留出患者生成独立折外结果。所有新训练须另行决定，当前未执行。

## 8. 最终五问

1. **找到可信患者级身份映射了吗？** 找到全局患者ID列表，未找到经核实的正式记录级映射。
2. **可核实患者、眼别及重复检查跨集合吗？** 当前不能；身份交叉计数未知，不是0。
3. **足以支持独立泛化主张吗？** 不足。身份独立性未核实，79例又已反复用于开发。
4. **提供者需补什么？** 上述最小身份、眼、访问、日期、配对、划分字段及记录连接键/版本字典。
5. **哪些训练和创新主张应暂缓？** 暂缓继续追逐79例指标的新训练/结构/权重搜索，以及患者级独立泛化、超基线最终模型和已证实创新效果主张；保留已有探索事实与限制。

本轮至此停止，等待进一步指令。服务器保持开启；未安排停止、关机或重启。
'''
write('数据独立性审计报告.md',report)

commands=f'''# 执行命令与读取范围

核心可复核脚本（均保存在本新目录；输出采用独占新建，不可原地重跑覆盖）：

1. 本地 `D:/python/python.exe -X utf8 "{P / 'scan_metadata.py'}"`。
2. 服务器 `/root/autodl-tmp/ei_reproduction_20261017/venv/bin/python /root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_patient_independence_followup_20261023/scan_metadata.py`，经已验证RejectPolicy桥接执行。
3. 服务器将仅server_audit.json、server_identity_coverage.csv、server_record_identity_missing.csv打包到本任务server_metadata_export.tar.gz。下载后sha256sum两端一致：d0e051d51fd8560ae0d245762e8949c7f0fafd5b0d641203bf8cf0c8790905d8；tarfile仅接受这三个平面普通文件，以xb方式解包。
4. 本地 `D:/python/python.exe -X utf8 "{P / 'inspect_raw_metadata.py'}"`。仅六个全局ID清单、正式train/val标注和公开元数据说明源码；不执行公开数据代码。
5. 本地stdin Python补充统计：读取raw_metadata_inspection.json定位根；对根/父两级Path.iterdir()取非Test、非ImageData条目名称；对六清单splitlines()统计空行、唯一token、重复行，写raw_scope_and_line_counts.json。未展开其他数据集或档案。
6. 本地 `D:/python/python.exe -X utf8 "{P / 'finalize_metadata_audit.py'}"`，生成当前交付。读取已保存审计JSON，复核源输入SHA，未读取模型/图片。
7. 工具层只读Get-Content/Get-ChildItem及JSON查看的目标限本任务新目录、已核实的代码/配置和以上清单；输入文件SHA总表列出实际源内容读取。项目候选只枚举名字，未读者SHA留空，不伪称已内容核验。
8. 公开来源：official_document_source.json和raw_metadata_inspection.json记载URL/读取时间/SHA；urllib.request只下载文档源码，无数据档案或Test资产。官方dataset.py曾通过网页查看源码，未保存整页原始字节，不能补造文件SHA；主要可审计配对依据使用已保存的utils.py/DataOrganizer.py快照。

首次解包前的期望SHA在上下文转写中多了一字符，断言停止、没有解包。随后重新执行服务器sha256sum核对实际64位值，与本地相同后才安全解包；这是审计操作转写纠正，不是数据修改。旧实验文件均未覆盖。

只读范围：扫描源码/说明/配置；train/val anno和metadata.pt；六个无划分无标签的全局ID清单；公开元数据说明。排除Test集合、图像目录、模型目录、历史归档内容、其他数据集。未从文件名生成患者身份；未关联或导出全局ID清单中的非train/val样本。

凭据只留已授权认证会话内存，不在本目录、命令清单或输出中保存。服务器交付另存只读源复核与同步回执。
'''
write('执行命令与读取范围.md',commands)

allreads=[]
for side,data in [('local',L),('server',S)]:
    for path,h in data['read_SHA_manifest'].items():
        allreads.append(dict(location=side,path=path,sha256=h,scope='source/config/train_val_metadata; see scan_metadata.py'))
for path,h in READS.items():
    allreads.append(dict(location='local',path=path,sha256=h,scope='audit input or six global catalogues; see builder and raw inspector'))
for x in R['official_code_sources']:
    allreads.append(dict(location='official_document',path=x['url'],sha256=x.get('full_document_sha256',x.get('sha256','')),scope=x.get('role',x.get('scope',''))))
allreads.append(dict(location='official_document',path=D['url'],sha256=D['full_document_read_SHA256'],scope=D['scope']))
# Inventory every current delivery file read during checking, separate from historical source entries.
for f in P.iterdir():
    if f.is_file():
        allreads.append(dict(location='new_delivery_artifact',path=str(f),sha256=sha(f),scope='new task file, aggregate/output verification'))
cs('输入文件读取与SHA256.csv',allreads)
js('final_conclusion.json',dict(time=STAMP,state='audit_completed_no_new_experiment',
    found_global_patient_and_eye_catalogues=True,verified_record_to_patient_mapping=False,
    train_unique_records=610,val_unique_records=79,patient_overlap='UNKNOWN',eye_visit_overlap='UNKNOWN',
    patient_independent_generalization_supported=False,source_local_server_record_metadata_equal=True,
    no_training=True,no_model_inference=True,no_Test_assets=True,server_keep_running=True,
    stop_after_audit=True,limitations='Global single-column catalogues found but trustworthy record linkage and current split provenance missing'))
print(json.dumps({'state':'deliverables_created','dir':str(P),'verified_patient_mapping':False,'new_training':False},ensure_ascii=False))
