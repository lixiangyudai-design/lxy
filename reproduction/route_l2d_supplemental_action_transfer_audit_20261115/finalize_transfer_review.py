from pathlib import Path
from collections import Counter
import csv,hashlib,json
import numpy as np

O=Path(__file__).resolve().parent;B=O.parent
def rc(n):
    with (O/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def rj(n):return json.loads((O/n).read_text(encoding='utf-8-sig'))
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
rows=rc('fit488_all1464_action_pairs.csv');summary=rj('transfer_summary.json');review=rj('review_receipt.json')
assert review['state']=='PASS_FIT_ONLY_ACTION_TRANSFER_ARITHMETIC'
prefs=[r for r in rows if r['has_unique_preference']=='True'];source=[r for r in prefs if r['action_name']!='CURRENT_FIXED_CANDIDATE']
assert len(rows)==1464 and len(prefs)==109 and len(source)==83
assert len({r['record_id'] for r in prefs})==82
assert len({r['record_id'] for r in source})==82
assert sum(int(r['fixed_candidate_gain'])==0 for r in source)==57
with np.load(O/'fit488_raw_action_pairs_NOT_TRAINED.npz',allow_pickle=False) as z:
    assert z['raw_descriptors'].shape[0]==1464 and len(z['record_ids'])==1464
    assert z['preference_mask'].sum()==109 and np.isfinite(z['raw_descriptors']).all()
    for i,r in enumerate(rows):
        assert r['record_id']==z['record_ids'][i] and r['action_name']==z['action_names'][i]
        assert int(r['action_gain'])==z['gains'][i]
        assert z['gains'][i]==z['loss_keep'][i]-z['loss_adopt'][i]
        assert int(r['true_label'])==z['labels'][i]

counts=rc('action_source_counts.csv');compare=rc('source_effect_comparison.csv');risk=rc('wet_to_dry_training_risk_case.csv')[0]
header='\n'.join(f"| {r['action_name']} | {r['helpful']} | {r['harmful']} | {r['preferences']} | {r['ties']} |" for r in counts)
effect='\n'.join(f"| {r['action_name']} | {r['preference_actions']} | {r['fixed_candidate_also_has_preference']} | {r['fixed_candidate_tie']} | {float(r['source_abs_change_median']):.6f} | {float(r['actual_candidate_abs_change_on_same_cases_median']):.6f} |" for r in compare)
doc=f'''# 补充动作监督能否迁移到当前固定候选

## 一、决策

**补充动作监督确实存在，可以增加训练侧的风险案例覆盖；它不能直接给当前固定候选贴同样标签。** 下一阶段若研究迁移，必须让学习对象明确依赖具体候选动作，而非只重复输入病例CLS。

本轮只处理锁定fit488。没有在内部122条或79例上评价新增分支动作，没有训练、模型前向、参数更新、阈值或混合权重搜索；当前部署候选、原选择器、114/122记录和保护失败结论均未改变。

## 二、实际数据与计数

原anchor保持不变。三个动作来源预先限定为：当前固定RAW候选、已有CFP分支输出、已有第二模块修正后的OCT分支输出。后两者都已经计算并保存在缓存中，且经过原有跨模态路径，不能称为相互独立的单模态证据。

| 候选来源 | 有益动作 | 有害动作 | 有明确优劣的动作 | 正确性相同 |
|---|---:|---:|---:|---:|
{header}

两个补充来源共83条有明确优劣的动作对，涉及82个唯一记录ID。合并当前26条后为109条动作对，仍涉及82个记录，较原动作监督多覆盖56条既有训练记录。

**109不是109个独立病例，也不是新增患者。** 同一病例可以出现不同候选动作；患者身份关系仍未核实。候选输出来自训练内的原链路，监督来源偏差没有因构造更多动作而消失。

原始完整数据也保留：488条×3种候选=1464条动作记录，其中109条具有唯一0/1偏好，其余为平局。未把两者都对或都错强制标成某个动作赢家。完整成本 `loss_keep`、`loss_adopt` 和差值均保存，以便后续另定合法训练目标。

## 三、为什么不能直接搬标签

定义 `gain=b_candidate-b_anchor`。83条补充偏好中，有57条在当前固定候选上是0增益，即其正确性没有变化。

例如，“换成OCT会错”并不等于“采用当前小幅融合修正也会错”。两者对应不同输出与不同幅度。

| 补充来源 | 补充偏好数 | 当前候选也有明确优劣 | 当前候选为平局 | 补充动作CFP变化绝对值中位数 | 同病例当前候选变化中位数 |
|---|---:|---:|---:|---:|---:|
{effect}

两个补充动作位于CFP/OCT输出端点，其路由位置分别为(1,0)、(0,1)；当前候选仍是内部融合结果。表中的变化量是原路由权重的绝对变化，不能当作临床效果强度。

原始CFP/OCT分数、类别映射、记录来源一致，因此没有更换骨干或分类头层级的问题；但动作幅度、候选分布和部分预测类别均不同。零端点权重只用于描述已有分支向量，没有传回要求正权重的原残差路由函数，也没有用端点替换正式预测。

### 一个容易误判的“全一致”

当某病例的原anchor正确时，任何非零0/1增益只能为−1；原anchor错误时，任何非零增益只能为+1。因此，在两种候选都具有非零增益的病例上，标签符号一致几乎是定义决定的，不能将它作为迁移成功的证据。

真正需要核验的是：对于具体动作及其幅度，模型能否区分“有益、有害、正确性不变”，而非只学到当前anchor在哪些病例上可能错误。

## 四、新增wet→dry风险案例的实际含义

完整记录：`{risk['record_id']}`，真实wet。

- 原融合anchor为wet，正确；CFP权重约0.051796。
- CFP分支自身预测PCV，OCT分支自身预测dry，两个分支argmax都错误。
- 采用已有OCT分支输出会将wet变成dry，构成明确负动作。
- 当前固定候选在同一病例仍预测wet，正确，CFP权重变化只有约−1.12e-8，没有发生类别改变。

因此，这例补充信息不是“哪条分支正确”的例子，而是**原融合形成正确第三类结果，退回某一分支反而破坏它**。它与当前研究的正确结果保护职责相关，但它的负标签只能对应这个OCT候选，不能直接贴给当前安全的固定候选。

沿原wet与候选dry的类别轴：anchor边际约+0.078833，OCT候选边际约−0.335938；概率最大变化约0.105937。它为训练侧提供了一条原26偏好未覆盖的wet→dry风险，但仍只有一条，不能声称已充分覆盖该类型。

这里没有按内部错误去挑一组新路由权重；两种来源都是预先声明、覆盖全488条的已有输出。没有增加内部标签到拟合集。

## 五、需要怎样改变监督职责

后续若只把不同动作复制到原病例8维输入，并排除所有平局，就主要扩充了“anchor是否正确”的例子；这个标量仍看不到具体是哪一个候选。它不能区分同一病例中“采用OCT有害”和“当前候选仍安全”的后果。

这并不意味着同一anchor下所有非零偏好会出现相反标签：其符号受anchor正确性约束。问题是不同动作可能分别有害与平局，或者有益与平局；缺少动作输入及平局处理，就无法学到这种差异。

下一阶段的输入必须能表示**参照与具体候选的结果及变化**；目标也必须对应这一个候选。现有22项原始描述可作为接口原料，但本轮没有挑选最终8维、拟合归一化或增加模型参数。

同时应区分它与以前失败的分支正确性估计：

| 项目 | 以前的分支正确性 | 待研究的动作风险职责 |
|---|---|---|
| 判断对象 | CFP/OCT分支是否正确 | 相对当前融合结果，某个具体候选是否值得采用 |
| 已有正确融合 | 不是明确的决策参照 | 必须作为保持动作及保护对象 |
| 两分支都错但融合对 | 单选正确分支无法表示 | 可以学习保留融合结果 |
| 输入要求 | 病例/分支证据 | 病例证据加具体候选后果 |
| 已验证有效 | 否 | 尚未验证 |

这只是职责与数据结构的差异，不是“又发现了新的病灶信息”或“新损失已经成立”。原分支标签与真实标签原本存在，此次只是按明确参照重新组织。

## 六、后续是否值得小规模验证

当前结果支持：可以继续准备一个候选条件化的匹配接口；无需获取新图像、运行主干或增加当前路由回归头，便能整理更广的训练侧动作结果。

尚不支持：直接把83条标签附加给当前固定候选后重新训练；端点监督能否迁移到较小融合修正、单例wet→dry风险能否泛化、是否能保持原mAP和全部正确预测，都没有实测。

如果下一阶段继续，先固定：

1. 部署仍只允许当前anchor和当前固定候选，补充来源仅作训练辅助。
2. 输入明确包含所比较的候选后果，不仅是病例CLS；字段及尺度在训练前固定，不能看内部效果挑组合。
3. 明确如何对平局记录处理以及按动作还是按记录归约。同一病例多动作不能在未说明时获得额外隐式权重。
4. 原保护条件、同容量和固定预算保持；要区分输入改变和监督扩充的作用，不能同时改变后只把收益归给其中之一。

**本轮到此停止，没有启动下一组训练。** 当前能给出的判定是“辅助风险监督可构造，直接标签迁移不成立，候选条件化迁移仍待验证”。若未来只复现原分支正确性预测而无法针对候选后果，应停止重复该方向。

## 七、数据与可复核交付

- `fit488_all1464_action_pairs.csv`：完整记录ID、动作对象、正确性成本、差值、预测与原始描述。
- `fit488_raw_action_pairs_NOT_TRAINED.npz`：原始结构化动作数据；不是最终模型输入或已批准训练集，不含内部122条。
- `action_source_counts.csv`、`source_vs_fixed_gain_cross_table.csv`、`source_transition_counts.csv`：计数和不能直接转移的证据。
- `source_effect_comparison.csv`、`source_fixed_coordinate_ranges.csv`：幅度及观察分布差异；不构成阈值或域一致性证明。
- `wet_to_dry_training_risk_case.csv`、`transfer_summary.json`：单例风险与结论边界。
- `source_manifest.csv`、`review_receipt.json`、`execution_log.json`、`SHA256SUMS.txt`：来源、复核和执行记录。

所有结果只来自训练内、上游已见过的记录；无独立患者或独立泛化结论，无Test、79例或内部122新补充动作评价。
'''
with (O/'补充动作监督迁移可行性审查报告.md').open('x',encoding='utf-8') as f:f.write(doc)
manifest=rc('source_manifest.csv')
for r in manifest:assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['SHA256_before']==r['SHA256_after']
wj('final_review_receipt.json',dict(state='PASS_SERIAL_RAW_PAYLOAD_AND_TRANSFER_SCOPE_REVIEW',
    raw_rows=1464,preference_pairs=109,preference_unique_records=82,
    extra_record_ids_for_supervision=56,new_independent_cases=0,
    source83preferences57fixed_ties=True,per_record_cost_identity_verified=True,
    deployment_candidate_unchanged=True,training_field_selection_not_done=True,
    no_new_fits=True,no_internal122_supplementary_evaluation=True,no_DEV79=True,no_Test=True,
    decision='Auxiliary action supervision available; direct relabeling invalid; transfer remains untested'))
files={p.resolve() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS.txt'}|{Path(r['path']).resolve() for r in manifest}
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(files,key=str):f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')
print(json.dumps({'state':'COMPLETE_READ_ONLY_TRANSFER_AUDIT','report':str(O/'补充动作监督迁移可行性审查报告.md'),
    'verified_raw_pairs':1464,'preferences':109,'unique_record_ids':82,'no_training':True,'old_sources_unchanged':len(manifest)},ensure_ascii=True))
