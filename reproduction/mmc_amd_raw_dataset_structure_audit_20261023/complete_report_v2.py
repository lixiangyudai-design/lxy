"""Additional train/val-only reference checks and Chinese read-only dataset report."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib,json,csv
P=Path(__file__).resolve().parent;ROOT=P.parents[1];reads=[]
def h(data):return hashlib.sha256(data).hexdigest()
def read(p):
    p=Path(p);data=p.read_bytes();reads.append(dict(path=str(p),sha256=h(data),bytes=len(data)));return data
def text(name,s):
    with (P/name).open('x',encoding='utf8') as f:f.write(s)
def js(name,d):text(name,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def cs(name,rows):
    with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
read(__file__);result=json.loads(read(P/'结构与元数据检查结果.json'));raw=Path(result['actual_dataset_root'])
catalogue={}
for sub in ['ImageSets','EyeSets']:
    for mod in ['cfp','oct']:
        catalogue[(sub,mod)]={s.strip() for s in read(raw/sub/(mod+'.txt')).decode('utf8').splitlines() if s.strip()}
checks=[];multi=[]
def key(p):return Path(p).name[2:-4].split('_')[0].replace('-trs','').replace('-ori','').replace('-flr','')
for split in ['train','val']:
    rows=[x.split('\t') for x in read(result['annotation_summaries'][split]['path']).decode('utf8').splitlines() if x.strip()]
    unique=dict(rows);dist=Counter()
    for rid,label in unique.items():
        cfp,oct_=rid.split(',');cc=cfp.split(' ');oo=oct_.split(' ');dist[len(cc)]+=1
        if len(cc)>1:
            multi.append(dict(split=split,class_name=label,record_sha256=h(rid.encode('utf8')),CFP_candidate_paths=cc,OCT_candidate_paths=oo,
                first_annotation_line=next(i for i,r in enumerate(rows,1) if r[0]==rid),patient_or_visit_inference='not performed'))
    for mod,index in [('cfp',0),('oct',1)]:
        refs={x for rid in unique for x in rid.split(',')[index].split(' ')}
        ids={Path(x).stem for x in refs};keys={key(x) for x in refs}
        checks.append(dict(split=split,modality=mod,unique_image_path_references=len(refs),exact_image_IDs_in_global_ImageSets=len(ids&catalogue[('ImageSets',mod)]),
            image_IDs_not_in_catalogue=len(ids-catalogue[('ImageSets',mod)]),official_string_eye_keys=len(keys),
            official_eye_keys_in_global_EyeSets=len(keys&catalogue[('EyeSets',mod)]),eye_keys_not_in_catalogue=len(keys-catalogue[('EyeSets',mod)]),
            verified_patient_linkage=False,verified_same_visit=False))
    multi.append(dict(split=split,CFP_candidates_per_unique_record=dict(dist),summary_only=True))
with (P/'训练验证图像引用与ID清单一致性.csv').open(encoding='utf-8-sig',newline='') as f:
    prior=list(csv.DictReader(f))
assert len(prior)==len(checks)
assert json.loads((P/'标注多图结构核查.json').read_text(encoding='utf8'))==json.loads(json.dumps(multi))

with (P/'正式训练验证类别分布.csv').open(encoding='utf-8-sig',newline='') as f:classes=list(csv.DictReader(f))
read(P/'正式训练验证类别分布.csv')
for x in result['raw_metadata_inventory']:assert h(Path(x['path']).read_bytes())==x['sha256']
assert all(x['image_IDs_not_in_catalogue']==0 for x in checks)
assert all(x['official_eye_keys_in_global_EyeSets']==0 for x in checks)
assert all(x['download_success'] for x in result['official_sources'])
assert all(x['local_exact_bytes_equal'] for x in result['official_sources'] if x['role'] in ['train','val'])
metadata_table='\n'.join('| '+x['relative'].replace('\\','/')+' | '+str(x['nonempty_rows'])+' | '+str(x['unique_nonempty_rows'])+' | '+str(x['duplicate_rows'])+' |' for x in result['raw_metadata_inventory'])
class_table='\n'.join('| '+x['split']+' | '+x['class_name']+' | '+x['annotation_rows']+' | '+x['unique_records']+' | '+x['unique_CFP_references']+' | '+x['unique_OCT_references']+' |' for x in classes)
report=f'''# MMC-AMD 原始目录结构与元数据只读检查报告

## Material Passport

- 类型：原始数据结构/元数据核查（ANALYZED；不表示模型或患者身份验证通过）。
- 检查时间：{datetime.now().astimezone().isoformat()}。
- 来源：本轮重新读取本地目录、六份ID清单、正式train/val标注、数据加载代码；对照官方公开说明/源码和train/val标注。
- 边界：只读；未训练、未推理、未读取Test图像/标签/特征/预测；未访问服务器。
- 保存：当前独立目录；历史报告、源码、标注和检查点均未覆盖。

## 1. 两个路径及实际根目录

用户提供的`D:\\桌面文件\\复现实验\\数据集\\mmc-amd-images`存在，是外层容器；其中实际存在`mmc-amd`子目录。因此本轮确认的**数据集根目录**为：

`{raw}`

实验settings.json的image_root实际指向该目录下的ImageData，与检查结果一致。实际结构如下（ImageData只确认存在，未进入或枚举图像）：

```text
mmc-amd-images/
└── mmc-amd/
    ├── EyeSets/
    │   ├── cfp.txt
    │   └── oct.txt
    ├── ImageData/        [存在；未遍历]
    ├── ImageSets/
    │   ├── cfp.txt
    │   └── oct.txt
    └── SubjectSets/
        ├── cfp.txt
        └── oct.txt
```

本地该容器的非图像目录已递归检查；未发现README、annotations目录、日期/检查表、CSV/XLSX身份映射或分集合Subject/Eye清单。六份清单是本地可见的元数据，原始图像不检查。不存在原始目录里的标注，不代表实验没有标注：正式标注位于项目datasplit中，见第5节。

## 2. ID清单格式与字段含义

六份都是无显式表头的单列文本，空行0、重复非空行0；原样token不复制到报告。下表是文件条目统计，**不是患者、眼或临床病例数量估计**。

| 相对路径 | 非空行 | 唯一非空条目 | 重复行 |
| --- | ---: | ---: | ---: |
{metadata_table}

字段含义据官方组织说明：ImageSets为图像ID清单、EyeSets为眼ID清单、SubjectSets为患者ID清单；cfp/oct区分模态。本地文件没有列名或数据字典，含义来自官方目录约定，不能据此假定每行与另一个清单同行相对应。[官方数据组织说明](https://github.com/li-xirong/mmc-amd)

列表长度不同，不能按行拼接成图像→眼→患者表；不能通过数字/左右眼后缀自行生成patient_id。ImageSets本地1094/1289个条目与公开图像数量说明有差异，原因未核实；可能需要版本/条目字典，但本轮不猜测、不删条目、不统计原始图像数量。

## 3. 图像、眼、患者与检查的关联证据

| 关联层级 | 实际证据 | 可以确认什么 | 不能确认什么 |
| --- | --- | --- | --- |
| 正式记录→图像引用 | train/val anno.txt第1列；逗号分模态、空格分模态内候选 | 路径候选与记录标签 | 是否一个患者/一次访问 |
| 图像引用→ImageSets条目 | 依官方ID加载约定，以文件stem与清单精确匹配 | 正式train/val候选引用均可匹配相应模态图像ID | 图像内容、患者独立性 |
| 图像名→官方眼键 | 官方get_eyeid源码；命名依赖函数 | CFP/OCT候选键一致；与本地EyeSets原样字符串匹配为0 | 不是提供者完整身份交叉表，不能把键视作患者ID |
| 眼ID→patient_id | 只有互不对齐的全局清单，无经核实交叉表 | 患者清单资产存在 | 记录所属患者、双眼所属关系 |
| 眼/患者→visit或exam | 未发现字段或表 | 无 | 重复检查、同次检查、多次访问 |
| 检查→日期/次序 | 未发现字段或表 | 无 | 时间关系与重复访问 |

图像ID与眼键的匹配仅用正式训练/验证引用，不把全局清单其他条目关联到样本或划分；未访问Test集合。完整覆盖统计在训练验证图像引用与ID清单一致性.csv中。这里确认了“官方代码层眼键解析规则存在”，但其输出含命名前缀，和本地EyeSets不是同一原样字符串格式。训练两模态各610个键、验证各79个键，直接匹配EyeSets均为0；不能认定ID无关系，也不能未经字典确认自行删前缀拼表。未获得从该键到本地EyeSets的官方规范化映射，更未获得到SubjectSets的患者映射。[官方键提取源码](https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/utils.py)

因此**患者级独立性无法核实；现有证据不足以确认存在或不存在患者泄漏。**患者/双眼/重复检查跨集合计数均未知，不能填0。已核对train/val记录ID和两模态全部候选路径精确不重叠，但路径级不重叠不是患者级独立性证明。

## 4. CFP/OCT配对与当前实际读取行为

应区分“官方旧配对代码”和“当前EI读取既有配对标注”两层。

官方DataOrganizer默认严格配对模式按两模态眼键相等组对；源码另有loosepair选项按同类别组对，但本轮**没有证据证明当前EI标注由loosepair生成**。官方get_eyeid依赖文件命名；不包含检查日期验证或患者交叉检查。[官方配对源码](https://raw.githubusercontent.com/li-xirong/mmc-amd/main/code/data/DataOrganizer.py)

当前EI的mmc_amdDataset直接读anno.txt的路径组，并不在getitem重新按patient_id建配对。data/dataset.py第186—202行：逗号分两模态；每模态内以空格分候选；训练时每模态随机选1张，验证时每模态按字符串排序取第1张。这是源码行为，本轮没有实例化数据集、没有解码图像或运行模型。

按官方眼键表达式逐一检查当前标注的**所有CFP和OCT候选组合**，610/610训练记录和79/79验证记录键一致；候选键与本地EyeSets原样匹配为0，格式关联仍需核实。两模态内部键的一致性仅支持配对命名规则兼容，不能证明同一次检查，也不能证明患者分组独立。

当前训练记录中OCT候选数分布：1张354条、2张181条、3张67条、4张5条、5张3条。验证为1张42条、2张24条、3张10条、4张2条、6张1条。另有**1条wet训练记录含2个CFP候选**，所以610条训练记录对应611个不同CFP引用；不能简单写成“610张CFP图像”。该记录的正式标注行号/记录哈希及候选路径保存在标注多图结构核查.json，未推断其患者身份、未修改标注。

## 5. 训练/验证类别分布及唯一记录

仅使用正式标注：

- `{ROOT / 'datasplit/mmc-amd_train_balance/anno.txt'}`
- `{ROOT / 'datasplit/mmc-amd_val/anno.txt'}`

每行两列：路径组与四类标签。唯一记录以完整路径组去重，标签一致性已检查；图像引用数量以模态内候选路径去重，不是实际打开的图像计数，更不是患者数。

| 集合 | 类别 | 标注行数 | 唯一记录 | 唯一CFP引用 | 唯一OCT引用 |
| --- | --- | ---: | ---: | ---: | ---: |
{class_table}
| train合计 | — | 1168 | 610 | 611 | 952 |
| val合计 | — | 79 | 79 | 79 | 134 |

**dry AMD确认是19条唯一训练记录，平衡后292行；其中包含19个CFP、36个OCT候选引用。**重复采样增加273行、约15.37倍曝光，不增加独立记录或患者多样性。19条记录不能称19位患者，36个OCT引用也不等于36个独立病例。

训练总1168行中有558行是重复记录行；验证79行、79条唯一记录。类别映射为no_amd=0、dry_amd=1、pcv=2、wet_amd=3。两集合全部候选图像路径精确交叉为0；未做图像内容重复检查或患者交叉推断。

## 6. 官方划分与当前EI的关系

本轮从EI官方仓库只下载并比较train_balance和val标注：**两份本地文件与当前官方对应文件字节及SHA256完全一致**。这确认当前正式标注的EI公开来源，而非仅因文件名相同推定。对应URL、读取快照SHA及比较结果保存在结构与元数据检查结果.json。[EI官方训练标注](https://raw.githubusercontent.com/ruc-aimc-lab/EI/main/datasplit/mmc-amd_train_balance/anno.txt)、[EI官方验证标注](https://raw.githubusercontent.com/ruc-aimc-lab/EI/main/datasplit/mmc-amd_val/anno.txt)

EI说明将论文划分放在datasplit中。MMC-AMD说明另列splitAP为患者分组零交叉划分、EI为模态完整子集；**没有从这些说明获得“当前EI划分就是splitAP患者分组划分”的可核验记录映射或生成证据**。因此官方来源一致不等于患者级独立性已证明。[EI数据说明](https://github.com/ruc-aimc-lab/EI)、[MMC-AMD划分说明](https://github.com/li-xirong/mmc-amd)

未下载splitAP数据档案，未打开其Test标注或当前EI的Test文件。官方说明/通用源码中出现Test字样不等于本轮读取了Test样本；所有实际数据文件读取都在清单中。

## 7. 事实、缺口与下一步

**已确认**：两个路径存在；根目录为实际mmc-amd子目录；有六份无表头单列全局ID清单、无重复行；本地正式train/val标注与EI公开标注完全一致；dry为19条唯一训练记录；两模态候选的官方解析眼键一致，但该键未与本地EyeSets直接对上；本轮未修改源输入。

**无法确认**：正式记录所属去标识化患者、同患者左右眼关联、重复检查、日期或相对顺序、是否同次检查配对、当前EI划分是否达到患者级零交叉；眼键与EyeSets格式对应、全局清单版本差异原因。不存在证据支撑“已经泄漏”或“肯定无泄漏”的结论。

**仍需向数据提供者索取元数据**，最小内容为：能连接当前记录/图像ID的稳定patient_id、eye_id与L/R/未知含义、visit_id/exam_id、日期或相对顺序、图像/官方眼键到本地EyeSets的规范化映射、CFP/OCT同眼/同次检查配对标识，以及EI与splitAP的对应/患者分组划分规则；同时索取字段字典、版本和缺失说明。不需要姓名、身份证号、详细地址。

如提供者不能提供可靠映射，可保留图像记录级开发探索结果，不能据此声称患者级独立泛化。本轮仅完成数据检查，不开展新实验；完成后停止，等待进一步指令。

## 8. 可复核附件

- 原始元数据文件与格式.csv：六份清单结构、条目及哈希。
- 正式训练验证类别分布.csv：行数、唯一记录、模态引用数。
- 训练验证图像引用与ID清单一致性.csv：正式引用的ImageSets/眼键覆盖。
- 标注多图结构核查.json：多CFP记录和候选分布，均来自train/val。
- 结构与元数据检查结果.json：路径、真实目录、来源快照、配对检查及范围。
- 输入文件SHA256.csv、补充读取SHA256.csv、交付清单.json：来源与完整性。
- 执行命令.md及两个脚本：可复核操作。脚本输出为独占新建，不能覆盖旧结果重跑。
'''
text('MMC-AMD原始数据结构与元数据只读检查报告.md',report)
cs('补充读取SHA256.csv',reads)
text('执行命令.md',f'''# 本轮执行范围和命令

1. PowerShell Get-Item核验两个用户路径；Get-ChildItem仅查看外层容器/根的直接条目，没有进入ImageData。
2. 读取本地data/dataset.py和之前保存的官方数据源码作为初步线索；最终证据重新下载官方源码快照并记录SHA。
3. `D:/python/python.exe -X utf8 "{P / 'inspect_dataset_readonly.py'}"`
4. `D:/python/python.exe -X utf8 "{P / 'complete_report_v2.py'}"`
5. 首次complete_report.py在眼键直连EyeSets的预期为0缺失断言处停止，报告尚未写出；保留该脚本及已生成CSV/JSON。实际观测是眼键全部不能原样直连，而不是ImageSets缺图。本轮据事实生成complete_report_v2.py，保留未知项，没有通过删前缀等办法强行匹配。
6. 本地完整性复核：对输入SHA清单逐文件重算，核对8行类别汇总、dry19/292、官方train/val字节相等、六单列清单无重复及无患者映射结论，生成交付清单。

官方浏览只访问MMC-AMD/EI主页与通用utils/DataOrganizer源码，未点击Test集合。脚本仅下载README相关节、通用代码和EI正式train/val标注；URL在结果JSON中。
初步旧源码读取路径：{ROOT / 'reproduction/demo_patient_independence_followup_20261023/official_data_utils.py'}；{ROOT / 'reproduction/demo_patient_independence_followup_20261023/official_DataOrganizer.py'}。只读，未修改。
脚本以纯Python文本/集合运算检查，不导入torch，不解码图片、不调用数据集构造器、不运行公开数据代码、不连接服务器。全局ID清单只做元数据统计及正式train/val引用检查，不导出其他样本或推断patient_id。
''')
print(json.dumps({'report_created':True,'output_directory':str(P),'all_image_reference_catalogue_checks_passed':True,'patient_independence':'UNKNOWN'},ensure_ascii=False))
