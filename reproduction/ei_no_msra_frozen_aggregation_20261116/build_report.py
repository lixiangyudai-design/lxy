"""Describe actual frozen outputs; no further model execution or optimization."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jread(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def cread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,s):
    with (P/n).open('x',encoding='utf-8') as f:f.write(s)
def save(n,z):write(n,json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False))
def cwrite(n,z):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(z[0]));w.writeheader();w.writerows(z)
p=jread(P/'protocol_locked.json');done=jread(P/'completed.json');checks=jread(P/'指标独立核验.json')
met=cread(P/'三组完整指标.csv');per=cread(P/'逐记录预测变化.csv');changed=cread(P/'发生类别变化的记录.csv')
assert done['model_parameters_and_buffers_unchanged'] and not done['MSRA_instantiated']
with np.load(P/'heldout122_no_msra_ABC.npz',allow_pickle=False) as a:z={k:a[k] for k in a.files}
y=z['labels'];count=z['counts'];eligible=count>=3
assert np.array_equal(z['B_OCT'][~eligible],z['C_OCT'][~eligible])
assert np.array_equal(z['B_mean'].argmax(1),z['C_mean_median'].argmax(1))
source_m1=ROOT/'reproduction/ei_msra_train_holdout_gain_audit_20261116/protocol_locked.json'
m1p=jread(source_m1);oldref=ROOT/'reproduction'/p['upstream_run']/'verified_download/heldout122_outputs.npz'
assert sha(oldref)==m1p['heldout_reference_SHA256']
with np.load(oldref,allow_pickle=False) as a:on={k:a[k] for k in a.files}
assert np.array_equal(z['ids'],on['ids']) and np.array_equal(y,on['labels'])
onoff=[]
for key,oldkey in [('A_single','new_EI_MSRA_single'),('B_mean','new_EI_MSRA_mean'),('C_mean_median','new_EI_MSRA_median')]:
    onoff.append(dict(condition=key,MSRA_OFF_correct=int((z[key].argmax(1)==y).sum()),MSRA_ON_correct=int((on[oldkey].argmax(1)==y).sum()),different_prediction_count=int((z[key].argmax(1)!=on[oldkey].argmax(1)).sum()),max_logit_difference=float(abs(z[key]-on[oldkey]).max()),evidence='Same rebuilt488 upstream and identical heldout122 IDs/labels; cached ON vs freshly measured OFF'))
cwrite('与既有MSRA开启结果的比较.csv',onoff)
instances=[]
names=['no_amd','dry_amd','pcv','wet_amd']
for row in changed:
    i=z['ids'].tolist().index(row['record_id']);lo,hi=z['offsets'][i:i+2];s=z['OCT_per_view_logits'][lo:hi];c=int(y[i]);competitor=3 if c==2 else 2
    instances.append(dict(record_id=row['record_id'],true_class=names[c],OCT_count=int(count[i]),A_prediction=row['A_single_prediction'],B_prediction=row['B_mean_prediction'],C_prediction=row['C_mean_median_prediction'],OCT_instance_predictions=json.dumps([names[v] for v in s.argmax(1)],ensure_ascii=False),comparison_axis=names[c]+' minus '+names[competitor],instance_margin=json.dumps((s[:,c]-s[:,competitor]).tolist()),median_adjustment_zero_by_structure=bool(count[i]<=2),CFP_prediction=row['CFP_pred'],A_OCT_route=float(row['A_OCT_route']),B_OCT_route=float(row['B_C_OCT_route'])))
cwrite('五例变化的逐图证据.csv',instances)
sources=[]
for rel,h in p['source_code_SHA256'].items():sources.append(dict(path='/root/autodl-tmp/ei_reproduction_20261017/code/'+rel,SHA256=h,role='original source; before/after verified on server',evidence='protocol_locked.json; completed.json'))
for n,h,role in [('checkpoints/EI/runs_0/best_model.pkl',p['EI_checkpoint_SHA256'],'frozen EI checkpoint'),('collections/heldout122/anno.txt',p['heldout_annotation_SHA256'],'only formal heldout annotation')]:
    sources.append(dict(path='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+p['upstream_run']+'/'+n,SHA256=h,role=role,evidence='protocol_locked.json; frozen_aggregation_probe.py'))
for path,role in [(P/'heldout122_no_msra_ABC.npz','new raw ABC outputs'),(P/'A_baseline_reproduced.npz','new baseline replay'),(Path(p['reference']),'previous exact EI baseline'),(oldref,'existing MSRA-on 122 reference; no new forward'),(source_m1,'MSRA-on reference hash source')]:
    sources.append(dict(path=str(path.resolve()),SHA256=sha(path),role=role,evidence='actual local file hash'))
cwrite('输入来源与SHA256.csv',sources)
tab='| 条件 | 正确数 | Accuracy | mAP | mAUC | Macro-P | Macro-R | Macro-F1 | mS2 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for r in met:
    tab+=f"| {r['condition']} | {r['correct']}/122 | "+' | '.join(f'{float(r[k])*100:.6f}%' for k in ['accuracy','mAP','mAUC','Precision','Recall','F1','mS2'])+' |\n'
case_table='| 记录标识（完整ID见CSV） | 真类 | OCT数 | 单图→均值 | 各OCT预测 | 真类相对竞争类的逐图分数差 |\n|---|---|---:|---|---|---|\n'
for r in instances:
    case_table+=f"| {r['record_id'].split(',')[0]} | {r['true_class']} | {r['OCT_count']} | {r['A_prediction']}→{r['B_prediction']} | {r['OCT_instance_predictions']} | {r['instance_margin']} |\n"
report=f'''## Material Passport

- 模式：预先固定的冻结前向对照及保存输出独立复算。
- Verification Status: VERIFIED（接口、同源输出、冻结、指标复算）；不代表独立泛化或创新通过。
- 研究问题：没有MSRA时，均值池化及中位数修正能否在新488上游训练链中增加最终分类收益？
- 数据：既有记录级训练外122条开发留出，非新患者独立评价。

# 无MSRA的EI单图、均值与中位数修正冻结对照报告

## 1. 实际执行与核验

加载原EI检查点，不实例化MSRA，不使用第三模块。源运行`{p['upstream_run']}`；该模型仅在488条记录上训练，未使用本轮122条记录进行参数优化，但这些122条已经反复用于开发，且患者映射未知。

检查点SHA256：`{p['EI_checkpoint_SHA256']}`。完整模型状态前后同为`{p['EI_state_SHA256']}`。

原EI单图A先完成全122条核验，ID、标签、四类最终logits、两路分数、路由及两路CLS与上一轮权威数组逐值一致，最大差0；通过后才运行B/C。使用原始CUDA BF16路径、原批量8及内存布局、确定性评估预处理；没有通过调整误差容限继续。

- A：第一、第二阶段均为原排序首张OCT。
- B：第一阶段首张固定，第二阶段逐候选CLS均值；通过原分类头和原路由。
- C：在B的逐图分类分数上执行原中心化中位数修正；保持B的路由不变。

候选变化时固定第一阶段OCT，让原模型自然重算第二阶段，临时只读hook替换postnorm OCT CLS；INT、第一阶段分数及CFP特征/分数逐值不变。新特征未与旧MSRA开启特征拼接。原代码、权重和缓冲区均未修改，全部模块eval，inference_mode，无优化器、反向或训练。未访问Test或79例开发集。

共122条、194张正式候选OCT；候选数分布1张67条、2张41条、3张11条、4张3条。服务器{done['GPU']}，实测冻结任务耗时{done['seconds']:.3f}秒，PyTorch峰值分配显存{done['peak_allocated_bytes']}字节；结束后GPU计算占用0、显存占用0 MiB。该耗时包含模型构建、校验、重复单图核验及导出，不是纯吞吐基准，也未包括未来训练成本。

## 2. 总体结果

{tab}

排序指标统一来自Softmax，P/R/F1采用Macro。A→B纠正2条、新增3条错误，净−1；B→C没有任何类别变化，正确数和混淆矩阵完全相同。B相对A mAP仅+0.081832个百分点、mAUC+0.634133个百分点，同时Macro-F1−0.725701个百分点、Accuracy−0.819672个百分点。C相对B mAP−0.042602个百分点、mAUC+0.020957个百分点，不能仅凭AUC上升称为更优。

CFP和OCT均经过原INT交互，不能把两个分支称为互相独立的纯单模态证据。上述结果也不证明OCT图像具有特定病灶或患者关系。

## 3. 哪一类受到影响？

| 类别 | 支持数 | A正确数及召回 | B/C正确数及召回 | 均值纠错/新错 |
|---|---:|---|---|---|
| no_amd | 31 | 31，100% | 31，100% | 0/0 |
| dry_amd | 4 | 2，50% | 2，50% | 0/0 |
| pcv | 29 | 21，72.4138% | 20，68.9655% | 1/2 |
| wet_amd | 58 | 47，81.0345% | 47，81.0345% | 1/1 |

PCV→wet由7增至8；dry→wet仍2。wet总正确数不变但有一进一出，不能说所有wet记录不受影响。

67条单OCT中，三条件所有logits逐值相同，均60条正确。55条多OCT中，A为41条正确，B/C为40条正确，所有5次预测改变均发生在该子集。多OCT中没有no_amd，不能调用要求四类齐全的统一函数填出完整四类Macro/AP/AUC；相应总体字段标记不可定义，并另外保存可定义的逐类指标及准确率，不把缺类当作零性能。

## 4. 五例取舍和逐图证据

{case_table}

均值纠正PCV的4603-l和wet的5349-r；新增错误PCV的4583-l、4666-r及wet的4296-l。表中实例顺序严格为正式候选路径排序，未按标签挑图。完整记录组、四类逐图logits、最终四类概率及路由见CSV。

这5例都存在PCV/wet类别证据分歧，均值可能让后加入图像的较强证据改变首张决策；同一个算术过程既会纠错，也会引入错误。比如4583-l真为PCV，首张PCV-wet为+0.75，另一张为−5.15625，均值后最终改判wet；5349-r真为wet，逐图wet-PCV为−0.90625、+2.953125，均值后反而纠正。这是当前分数行为，不等于证明哪张图像包含病灶、哪张图像有害，或已有推理时规则能判断可信图像。

三条新增错误中，4666-r的CFP分支仍正确；另两条CFP也错误。所有5条融合类别变化均与OCT分支类别变化一致，路由同时按原模型自然改变。没有通过固定/改权重构造有利预测，不能由这一观察断言路由是唯一根因。

## 5. 本轮最具体的结构发现：两张OCT时，中位数修正严格为零

现有`reproduction/ei_dsmil_patch_interface_20261108/median_readout.py`先将逐图分数按类别均值中心化，计算逐类别中位数，再减去中心化分数的逐类别均值，并将差值加回原均值CLS分类分数。

当K=1时中位数等于均值；当K=2时，代码将两个中间值取平均，因此中位数也等于均值。故K≤2的修正严格为0。这是原实现定义，本轮对全部108条K≤2记录的OCT修正分数逐值检验通过，未改变此规则。

**三条新增错误全部K=2，所以现有稳健修正对它们没有作用空间。** 只有14条K≥3记录实际发生中位数分数变化，其中没有一例最终类别翻转。它在本轮没有新增纠错，也没有新增错误；不能把“没有新增错误”当作额外有效性。

这揭示了当前实现的覆盖边界，而不是自动证明应增加某个新模块。将中位数修正系数放大也不能让本来为0的K=2修正产生作用；本轮没有尝试这种调参。对于两张图的相反证据，仅凭均值或中位数，尚无独立依据决定应信哪一张，必须避免从已知真标签反推规则。

## 6. 移除MSRA是否修好了第二模块？

将本轮OFF结果与既有同源MSRA-ON缓存对齐：A、B、C各自的122条预测类别，在ON/OFF之间均完全一致（不同类别数均为0），但分数不同。因此，本轮第二模块缺少净纠错不能简单归因于MSRA；移除它并未消除这些聚合取舍。旧610上游的开发/历史Test结果属于另一个训练链，未混入本轮指标。

## 7. 决策及下一步边界

**NO-GO：当前证据不支持将中位数修正作为已验证有效的第二独立创新，也不支持在这个结果上继续默认训练第三模块。** 均值池化可保留为简单对照与既有探索记录，本轮却未取得净分类收益，不能将之前79例上的增益视为必然可复现的性能承诺。

当前具体未解决的问题是：同一记录的候选OCT可能给出方向相反的疾病分数，等权平均没有判断哪条证据可信；原中位数修正又覆盖不到两候选冲突。它是否值得成为新研究切入点，仍缺少训练外、可在推理时识别可靠方向的证据。仅有本轮5例不足以据此开发或宣称新方法，不能只围绕这3条新增错误制定规则。

本轮到此停止，不训练、不追加聚合函数、不调权重、不重新测Test。下一阶段若继续，先在现有训练记录缓存中核对同类冲突及其可识别性；缺少新上游训练侧逐候选缓存时应明确记录，不自动提取或训练，不再用本批122或Test反复追分。

## 8. 解释自审与证据局限（11项）

| 项目 | 处理 |
|---|---|
| 辛普森悖论 | 分开报告整体、单图、多图和四类，不混合不同上游 |
| 生态谬误 | 不由分数变化推断病灶或单个患者生理机制 |
| 选择偏倚 | 122历史多轮开发，患者身份未知 |
| 碰撞偏倚 | 不按已知正确性挑样本生成规则 |
| 基础率忽略 | 完整支持数；dry只有4条 |
| 均值回归 | 不把旧79例较好结果视为必然稳定 |
| 幸存者偏倚 | 全部记录、纠错和新增错误均保留 |
| 多重探索 | 仅固定A/B/C，无网格或标签拟合 |
| 分析自由度 | 未修改中位数定义、没有追跑条件 |
| 因果混淆 | 逐图分数仅解释当前计算，不证明根因或临床意义 |
| 反向因果 | 不由结果下降断言代码有错或图像有害 |

交付包括三组总体指标、逐类与混淆矩阵、逐记录预测、单/多图分组、194张逐图分数、五例证据、权重/源码来源、运行回执及完整哈希。所有数字可从保存原始数组独立复算。
'''
write('无MSRA三组冻结对照报告.md',report)
save('完成状态与自审.json',dict(status='COMPLETE_STOPPED',decision='NO_ADDITIONAL_CLASSIFICATION_GAIN_FROM_CURRENT_MEAN_MEDIAN',A_baseline_bitwise_exact=True,MSRA_instantiated=False,model_state_unchanged=True,optimizer_steps=0,backward_calls=0,Test=False,dev79=False,M3=False,total_records=122,correct=[101,100,100],mean_corrected=2,mean_new_errors=3,median_additional_prediction_changes=0,new_errors_all_K2=True,median_K1_K2_identity_verified=True,MSRA_ON_OFF_prediction_differences=[r['different_prediction_count'] for r in onoff],patient_independence='UNKNOWN',independent_generalization=False,fallacy_selfcheck_items=11,no_automatic_followup=True))
save('execution_log.json',dict(commands=['venv/bin/python frozen_aggregation_probe.py on server','D:/python/python.exe -B analyze_frozen_outputs.py','D:/python/python.exe -B build_report.py'],scope='new488-trained original EI; existing heldout122; no MSRA or M3',forward_seconds=done['seconds'],GPU=done['GPU'],source_inputs='protocol_locked.json and 输入来源与SHA256.csv',actual_read_images='Only formal heldout122 sorted CFP and its own OCT candidates; no rehash or directory scan',original_files_before_after_equal=True,errors=[],stopped='Fixed A/B/C finished; no additional experiments or training',not_executed=['training','backward','optimizer','Test access','dev79 evaluation','new weight/threshold fitting','new architecture']))
allfiles=sorted(f for f in P.iterdir() if f.is_file() and f.name!='SHA256SUMS.txt')
write('SHA256SUMS.txt','\n'.join(f'{sha(f)}  {f.name}' for f in allfiles)+'\n')
print(json.dumps(dict(state='REPORT_COMPLETE',report=str(P/'无MSRA三组冻结对照报告.md'),MSRA_on_off=onoff,files=len(allfiles)+1),ensure_ascii=True))
