"""Cost/design reports only. No fold configuration, hyperparameters, training or inference."""
from pathlib import Path
from datetime import datetime
import json,csv,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
def load(n):return json.loads((P/n).read_text(encoding='utf8'))
def write(n,t):
    with (P/n).open('x',encoding='utf8') as f:f.write(t)
def save(n,x):write(n,json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def cs(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
ev=load('collected_cost_evidence.json');S=ev['stage_summary'];sm=ev['smaller_stage_seconds'];cm=ev['cost_model']['historical_full_data_reference']
lo=cm['low_GPU_hours'];mid=cm['middle_GPU_hours'];hi=cm['high_GPU_hours']
runtime_rows=[[label,steps,f'{sec:.3f}',f'{sec/60:.3f}'] for label,steps,sec in [
    ('CFP单模态MoR',2940,S['CFP_MoR']['total_time_seconds']),('OCT单模态MoR',3234,S['OCT_MoR']['total_time_seconds']),
    ('EI联合融合',1911,S['EI_fusion']['total_time_seconds']),('冻结原EI训练MSRA',1470,sm['MSRA']),
    ('冻结EI缓存＋短预检','610+79记录',sm['cache_and_preflight']),('DeMo＋plain双臂','1470步/臂',sm['DeMo_plus_plain']),
    ('DeMo门控前缓存＋短预检','610+79记录',sm['pregate_and_preflight']),('D2门控至末次验证',1470,sm['D2'])]]
runtime_table=table(['历史阶段','更新/记录数','已观察秒数','分钟'],runtime_rows)

pipeline='''flowchart TD
    P[外部DINOv2-B-reg4原始预训练]
    U0[CFP MoR与分类头：任务训练]
    U1[OCT MoR与分类头：任务训练]
    E[EI：两轮模态MoR／INT MLP／二轮分类头／route]
    M[冻结所选EI；训练PatchSMSAAdapter 198016参数]
    A[EI＋MSRA原分类输出]
    T[冻结EI＋MSRA；重新提取CLS与Patch缓存]
    D[DeMo：HDM、专家、原门控、BN、分类器]
    C[保存门控前groups与experts]
    G[D2：仅reduce.0与gate_q／gate_k四张量适配]
    B[D2分类输出]
    O[两分支配套、全链路训练外预测]
    F[G0／C1融合权重拟合与受约束选择]
    V[未参与拟合的开发／独立患者评价]
    P --> U0
    P --> U1
    U0 --> E
    U1 --> E
    E --> M
    M --> A
    M --> T
    T --> D
    D --> C
    C --> G
    G --> B
    A --> O
    B --> O
    O --> F
    F --> V
'''
write('pipeline_dependency.mmd',pipeline)

dep=f'''# 完整训练链路与必须重建的组件审计

核算时间：{datetime.now().astimezone().isoformat()}。本轮仅读取已知源码、配置、训练/验证专用日志与回执；不训练、不运行模型、不读Test、不扫描原始图像、不重新扫描全项目文件名。

## 1. 真实依赖图

```mermaid
{pipeline}```

本图是源码依赖，不是本轮启动的任务。MSRA在此专指PatchSMSAAdapter，不是另一套网络。EI与D2共享同一个折内EI＋MSRA特征来源，因此每个折只需建立一次共同上游，不能把两分支算成两套重复EI训练。

## 2. 按实际源码逐阶段回答

| 阶段 | 在610条任务记录上拟合/继承的信息 | 当前79例用于选择吗 | 排除一折后怎么办 |
| --- | --- | --- | --- |
| 外部DINOv2 ViT-B/14 reg4原始预训练 | 配置指向weights/dinov2_vitb14_reg4_pretrain.pth；不应混入本任务已训练MoR/头 | 本任务未以79例训练该原始外部权重；外部数据与患者交叉的原始证明未补齐 | 可按同一外部预训练起点复用；不能把任务微调后的整个checkpoint称作外部预训练 |
| CFP/OCT单模态MoR | BaseNetWithFC冻结普通backbone参数，开放lora_as/lora_bs/route及fc；这些任务拟合结果构成两轮EI初始化 | 各自best由79例valid/ap选择 | 分别在折内训练集合重训任务MoR/路由/分类头；原始冻结DINO权重不需要从零重学 |
| EI联合阶段 | _build_ei将两份单模态模型分别加载到first/second；新增INT的LayerNorm/MLP、二轮fc、两模态route；继承MoR可训练状态并使用原辅助损失 | 原EIbest441在79例选出；整个run到1911才停 | 在合规折内单模态起点重建EI并重训任务可训练部分及相关分类/路由；不能载入全训练best441 |
| 冻结EI的MSRA补救 | load_frozen_baseline载入原EIbest并冻结全部；仅两路smsa_adapters共198016参数可训练，无新增BN；位置在二轮最后block前的patch支路 | best147在79例选出；实际训练1470步 | 载入该折EI，重新零初始化并训练MSRA；不能复用当前7f5a...完整EI＋MSRA |
| 两模态token缓存 | 冻结已拟合EI＋MSRA提取，包含任务标签/样本拟合的表征影响 | 缓存曾复现同79例基线；未脱离既有选点 | 每个折从自己的模型重新提取训练/内层选择/OOF留出记录特征；同一折两分支共享，不可跨折复用旧全训练token |
| 原DeMo双模态头 | 可训练的两模态投影、HDM查询/注意力、三组专家、reduce/gate_q/gate_k、bottleneck/classifier；专家BN、reduce BN及bottleneck BN运行统计均来自该训练数据 | 独立DeMobest441在79例上选出；完整预算1470步 | 在折内token上重新初始化并训练DeMo允许训练的参数与BN统计；原架构明确固定项可保留相同无任务拟合的初始常量，但不能整体载入全训练441 |
| 门控前groups/experts缓存 | 依赖该EI＋MSRA和DeMo441的全部上游拟合与BN状态 | 继承上游选择 | 从该折新DeMo重新提取；不能沿用全训练train_intermediates |
| D2适配 | 只改reduce.0.weight/bias、gate_q.weight、gate_k.weight，共20544参数；其余专家/BN/分类器冻结，demo.eval固定旧BN运行统计 | 735步在同79例上选出；完整1470步 | 从该折DeMo起点重做门控适配及折内选择；冻结不清除上游已见记录的信息 |
| G0/C1融合 | 当前未拟合；必须依赖真正配套训练外输出 | 当前禁止用79例拟合参数/正则化 | 先取得合格OOF与足够样本，再锁定训练内部拟合与选择协议；本轮不选权重或正则化 |

EI中route_feature.detach及second score.detach用于限制特定损失的梯度路径，不等于整个EI冻结或没有任务拟合。当前配置不是重新学习全部DINO参数的“从零训练”，成本核算沿用真实PEFT与EI实现。

## 3. 源码与检查点的明确连接

- `{ROOT / 'nets/models.py'}`：_build_ei读取pretrained_configs/pretrained_ckpts，并分别构造first/second backbones；单模态fc被加载，二轮fc重新初始化。
- `{ROOT / 'nets/base_net.py'}`：mor路径的requires_grad规则。`nets/processor.py`的training=False只是不建优化器，不自动重置任务参数或数据来源。
- `{ROOT / 'reproduction/smsa_frozen_repair.py'}`：全局REF、load_frozen_baseline、attach_frozen_adapters和优化器只保留MSRA参数。
- `{ROOT / 'reproduction/smsa_frozen_seed0_20261019.py'}`：原Trainer/Accelerate、1470预算，验证时记录选点及保存完整模型。
- `{ROOT / 'reproduction/demo_paired_screen_20261022/screen.py'}`：从已选MSRA基线提取token，训练DeMo与plain，保存best_head，输入布局与mask由EIFeatureTap确定。
- `{ROOT / 'reproduction/demo_gate_readout_adaptation_20261022/experiment.py'}`：checkpoint()硬指原DeMo441，prepare提取groups/experts，run只在缓存上适配D2。
- `{ROOT / 'reproduction/demo_gate_readout_adaptation_20261022/adaptation.py'}`：D2四张量白名单，train()强制demo.eval，保留全部既有BN统计。

来源链关键记录：原EIbest441 SHA=0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63；EI＋MSRA所选best147 SHA=7f5acc62ba2a152b600c1a0c3513d041ba98f77b0b4fe9aeb515c9586ab38dc5；DeMo441与D2735来源已在上一轮source审计核实。当前只核对源码/来源回执，不重新加载服务器大权重，不声称本轮完成新状态重放。

## 4. 哪些可复用，哪些不可以

可复用：未被本任务覆盖的外部预训练；网络架构、确定的图像预处理定义和无任务拟合常量；每个新折内一次生成的共同EI＋MSRA特征可供其EI预测与DeMo训练共用。原图只共享只读来源，本轮不重新访问。

不可作为留出独立模型复用：当前两单模态MoR/分类头、全训练EI的INT/fc/route/MoR、当前MSRA、已选DeMo专家/门控/分类器及BN运行状态、D2门控、这些模型生成的旧token/groups/experts。原外部预训练绝不等于整个当前已微调视觉编码器。

**只重训D2、冻结现有EI和DeMo仍有上游训练内偏差。**上一轮日志已证实D2735用过全部610条；即便新D2不见某折，其上游仍可能见过，不能包装成完整OOF。

## 5. 为何不是改一个数据列表就能做OOF

存在实际工程改造点，当前未修改：

1. _build_ei把run_num按3取模后解析两个单模态checkpoint。run_num是旧重复实验编号，不是fold_id；未来必须显式隔离每折路径与SHA，避免错误加载另一折或全训练权重。
2. smsa_frozen_repair.REF与DeMo/D2的baseline_reference、checkpoint441路径均指当前全数据任务；未来需要每折来源绑定，不能默认载入。
3. screen/experiment含610/79断言、固定79例验证循环和既有balanced_index；需要按折重建IDs、标签、采样及缓存核验，不能沿用全数据索引。
4. 当前79例参与各阶段模型选择。未来应在折内训练侧安排选择；外层留出不得用于其上游训练、BN拟合或选点。内部选择/嵌套验证可能增加额外模型实例，成本UNKNOWN，不能承诺只要K次就完全覆盖。

上述程序适配和审计的人力、调试时间均UNKNOWN。没有为测时间启动新预检。
'''
write('full_pipeline_dependency_audit.md',dep)

scenario_table=table(['情景','同历史全数据规模的一条链参考GPU小时','依据及限制'],[
    ['低',f'{lo:.4f}','历史最快完整验证周期速率×历史实际更新数，叠加已观察小阶段；不是新选训练预算或实际下界'],
    ['中',f'{mid:.4f}','历史累计时间直接相加；DeMo用原双臂总时长作为保守计时代理'],
    ['高',f'{hi:.4f}','CFP/OCT/EI按Trainer实际200个loader轮次及最慢已观察验证周期速率；非严格耗时上界']])

paths=[
 dict(path='A_existing_complete_OOF',status='BLOCKED_NO_VERIFIED_ARTIFACT',required_retraining='None only IF genuinely existing paired full-chain OOF and manifests can be recovered',
    available_prediction_evidence='Previous source audit: no qualified pair; no new filename scan',
    pipeline_instances='0 new training if valid artifacts exist',actual_new_GPU_hours='0 conditional on existing artifacts; not currently available',
    low_full_data_reference_GPU_hours='0 conditional',middle_full_data_reference_GPU_hours='0 conditional',high_full_data_reference_GPU_hours='0 conditional',
    hourly_GPU_price='UNKNOWN',GPU_rent='0 new training if retrieval only; transfer/storage/human work UNKNOWN',
    memory='No new GPU needed to verify outputs',disk='OOF outputs and manifests size UNKNOWN',
    holdout_class_counts='UNKNOWN; coverage must be audited',main_risk='False OOF names or upstream full-train information; patient identity unresolved',
    output='Traceable paired OOF and excluded-ID manifests if source provider actually has them'),
 dict(path='B_record_level_honest_holdout',status='DESIGN_ONLY_NO_SPLIT_SELECTED',required_retraining='CFP task MoR/head + OCT task MoR/head + EI task layers + MSRA + DeMo expert/BN/readout + D2 gate',
    available_prediction_evidence='Current full-train checkpoints/caches ineligible for holdout',
    pipeline_instances='At least1 complete chain; extra inner selection UNKNOWN',actual_new_GPU_hours='UNKNOWN: holdout counts and model selection not fixed',
    low_full_data_reference_GPU_hours=f'{lo:.6f}',middle_full_data_reference_GPU_hours=f'{mid:.6f}',high_full_data_reference_GPU_hours=f'{hi:.6f}',
    hourly_GPU_price='UNKNOWN',GPU_rent='T_B * price_P + idle/storage charges UNKNOWN',
    memory='Historical EI preflight22.578GiB on3090; future exact peak UNKNOWN',disk='Historical known checkpoint+token lower bound6.0147GiB plus MSRA/pretrain/temp UNKNOWN',
    holdout_class_counts='h_no_amd,h_dry,h_pcv,h_wet all UNKNOWN_UNASSIGNED; total train155/19/144/292',
    main_risk='No reliable patient grouping; sparse dry; training size and inner selection affect runtime',
    output='Honest heldout predictions for subset only; record-level exploratory if patient map absent'),
 dict(path='C_full_cross_fitted_predictions',status='DESIGN_ONLY_K_NOT_SELECTED',required_retraining='Same full task-fitted chain per fold; fold-specific features/experts/BN/D2; external raw pretrain reusable',
    available_prediction_evidence='No existing qualified full OOF; current global features cannot substitute',
    pipeline_instances='K complete chains minimum; nested selection/refits extra UNKNOWN',actual_new_GPU_hours='UNKNOWN: K, fold sizes and inner selection not fixed',
    low_full_data_reference_GPU_hours=f'{lo:.6f}*K + UNKNOWN overhead',middle_full_data_reference_GPU_hours=f'{mid:.6f}*K + UNKNOWN overhead',high_full_data_reference_GPU_hours=f'{hi:.6f}*K + UNKNOWN overhead',
    hourly_GPU_price='UNKNOWN',GPU_rent='T_C * price_P + idle/storage charges UNKNOWN',
    memory='Sequential folds need one-chain GPU capacity; parallel requirement not selected; future peak UNKNOWN',disk='If all caches retained: reference >=6.0147*K GiB plus per-foldMSRA/temp and shared raw pretrain UNKNOWN',
    holdout_class_counts='Per fold approx floor/ceil(class_count/K) only if feasible stratification; actual counts UNKNOWN',
    main_risk='Patient mapping absent; dry19 record cap and fewer unknown patients; fold-selection dependence; K not chosen',
    output='Up to610 record-level OOF rows if complete coverage; independent patient count UNKNOWN')]
cs('three_path_cost_comparison.csv',paths)

cost=f'''# 三路径成本口径、假设与未核实项

## 1. 可核实的历史耗时

硬件记录为{ev['gpu']}，以下按单卡占用折算；配置FP32单模态、BF16 EI，448、batch8。只读各训练模型目录的log.csv（仅train/valid）与专用started/completed回执，未打开包含预测/评估混合内容的seed0/seeds12整段日志。

{runtime_table}

原三阶段log.csv的total_time由trainer.py的time.time()-start_time记录，单调无重置；因此是训练＋验证区间累计时间。MSRA、缓存及头阶段按ISO时间差求得。表中时间不是GPU内核计时，是单卡程序占用的历史代理。

DeMo的145.570秒包含plain和DeMo两臂；单DeMo独立耗时UNKNOWN，不能直接除2。这里只将双臂总时间当保守代理，不宣称严格上界。D2计到末次1470验证，随后小checkpoint落盘未单独计时。原MSRA选147步仅95.129秒、D2选735仅约10秒，但这是在旧79例上事后选出的时点，不能用来承诺未来只训练这么久。

参考总数：{cm['middle_seconds']:.3f}秒＝{mid:.4f} GPU小时，约{mid*60:.2f}分钟。无需在最小链中重跑旧失败门控/联合SMSA、D1/D3、其他种子；两分支共享同一折EI＋MSRA，避免重复上游训练。

## 2. 低中高情景

{scenario_table}

这三数都是**同历史全数据规模、同硬件条件的一条链参考情景**，不是已选留出方案的低中高报价，也不是置信区间。高情景使用Trainer真实外层200个loader轮次，历史每轮1168/8=146批，最多29200更新/阶段；不是本轮选择新训练预算。低/中沿用历史更新数仅作账目比较，不能把旧79例选点强加给新折。

重要区分：配置total_epochs=50只定义学习率调度7350步，并不强制停止；优化器将之后学习率钳在eta_min，Trainer仍由patience10或range(200)结束。若仅计算跑到50轮调度末端，历史速率参考约4.6663小时，但它不是训练上限。本轮已在交付前纠正该初始解释，详见cap_interpretation_correction.json。

真正B的时间为：两单模态＋EI＋MSRA＋本折特征提取＋DeMo＋门控前缓存＋D2＋启动/最终保存/新协议调试/内层选择。留出类别数、训练侧平衡后行数B_f及内部选点未知；原Trainer的间隔公式为floor(B_f/batch)+1。少用训练记录可能减少工作量，但内部验证规模、停止点、IO及新GPU吞吐都能改变时间，不能简单按留出比例保证同比减少。

C若需要K个外折，首阶历史参考为K×{mid:.4f} GPU小时；200轮循环情景K×{hi:.4f} GPU小时，另加UNKNOWN的内层选择/重拟合/缓存管理等。K没有选定；若正则化选择需要嵌套重建，实际模型实例数可能超过K。未假定可以可靠按患者分折。

## 3. GPU显存、磁盘与租金

- CFP/OCT历史短预检peak_cuda各约9.2577GiB；EI历史预检约22.5782GiB，3090的24GB级显存是当时可运行的参照，未来正式折峰值UNKNOWN。
- MSRA真实4例重复batch8短前后向预留峰值3.3828GiB；DeMo短预检预留峰值2.5254GiB。它们不是全程峰值；D2单独正式峰值UNKNOWN。本轮没有新冒烟测试。
- 历史一套两单模态＋EI checkpoint共2,119,167,458字节；689条两模态token缓存4,339,046,400字节（4.041GiB）。两者已知合计约6.0147GiB。这个数**不是完整磁盘需求**，还未包括MSRA完整checkpoint、共享外部预训练、额外头权重、临时写盘、日志及安全余量（均UNKNOWN）。
- 每条记录缓存大小固定2×1025×768×4=6,297,600字节，可据以后实际记录数核算。门控前两份现有NPZ总975,603字节；不同折实际压缩率UNKNOWN。
- 若同时保留各折所有缓存/检查点，已知参考部分随K增加；串行可降低同时运行GPU需求，但不能默认自动删除任何历史或新折证据。本轮不创建/删除缓存。
- 当前GPU时租、套餐、存储费、空闲计费规则均UNKNOWN，未虚构人民币单价。费用公式：GPU占用小时×实际时租P＋存储/空闲费用。按历史链参考为{mid:.4f}P；K折为{mid:.4f}KP；这些不是最终订单报价。

## 4. 仍未知的成本

真实新折停止点；内部验证及G0/C1正则化选择是否需嵌套重建；折内患者/类别数量；程序从固定610/79改为折内规模的开发工时；模型加载/最后保存/运行间空闲时间；新GPU/CPU/存储吞吐；可靠患者映射取得时间；实际租价。都没有通过启动训练来补测。
'''
write('cost_assumptions.md',cost)

fold='''# 四类记录、诚实留出与折外可行性

## 1. 现有数目与独立性

| 类别 | 唯一训练记录n_c | 平衡后行数 | 现有开发验证记录 |
| --- | ---: | ---: | ---: |
| no_amd | 155 | 292 | 20 |
| dry_amd | 19 | 292 | 20 |
| pcv | 144 | 292 | 20 |
| wet_amd | 292 | 292 | 19 |
| 合计 | 610 | 1168 | 79 |

这是已核验的记录数，不是患者数。重复采样不创造病例多样性；同患者双眼/访问是否跨集仍无法核实。患者、眼和检查映射沿用已有审计缺口，不重新扫描图像。

## 2. 路径B的留出四类实际数量

本轮未选任何记录或留出比例，因此实际h_no_amd、h_dry、h_pcv、h_wet均为UNKNOWN_UNASSIGNED，不能填一个人为方案。训练侧数量将是155−h_no_amd、19−h_dry、144−h_pcv、292−h_wet。

仅从“训练/留出都出现每类”的必要条件看，dry可分数量为1≤h_dry≤18；这只是记录级算术约束，绝不是建议样本量，也不表示1例能可靠拟合/评价。若要额外内层选择正则化或各阶段checkpoint，会继续分割本就稀缺的dry记录。患者分组还可能让这些记录集中于极少患者，实际可行数量UNKNOWN。

## 3. 路径C的折数限制（不选择K）

若要求每个记录级外折至少1条dry，必要条件K≤19；分层可行时每折该类大致floor(19/K)或ceil(19/K)，其他类按155/144/292类推。该上限既不是推荐折数，也不保证训练、内层选择和验证稳定。

未获得patient_id时，可靠患者GroupKFold是否存在、每折独立患者数及同眼重复检查分配均UNKNOWN。即使全610记录各有一次正确OOF预测，也只能声称610条记录级OOF，不等于610位独立患者；不同折训练集合又高度重叠，不能把折模型当独立重复实验报告均值显著性。

## 4. 究竟需要多少独立样本

**严谨验证所需独立患者样本数当前为UNKNOWN，不能由“只有四个λ”推算出来。**至少还缺：真实患者数与类分布、每患者多记录相关性、要检出的最小实用收益、可接受PCV/dry损害或区间宽度、统计把握度/置信水平，以及评价终点和配对错误发生率。

四个权重由全体记录的分数和标签共同拟合，并不是某个权重只使用19条dry；但dry正类表现与保护条件仍主要由极少病例决定。多参数、正则化强度选择和额外划分共同增加过拟合/选择不稳定风险，不能因为4<19就认为足够。

在已开发79例中，1个样本等于约1.2658个Accuracy百分点；PCV/dry各20例时1例就是5个召回百分点，wet19例时1例约5.2632个百分点。这说明旧69/79与PCV保护对少数记录很敏感，不是未来效果或样本量预测。现有79例不能改名为新的独立评价队列。

## 5. 最小的数据先决条件

先获得可联结正式记录的去标识patient_id、eye/laterality、visit/exam及日期/顺序与配对/划分规则；核实有效独立患者与各类人数。若只能做记录级探索，应先明确降级目标，不能据此强称患者级泛化。

如取得未参与两支训练及模型选择的新患者融合拟合队列，可另立协议考虑用现有冻结模型生成训练外输出来避免重训；但这不属于把旧610条变成OOF，也不允许使用Test或当前79例替代。本轮没有确认这种队列，不推理、不实施替代路径。
'''
write('fold_feasibility.md',fold)

recommend=f'''# Go / No-Go 建议

## 唯一决策：C．目前无法判断

不是因为完全没有耗时证据：干净历史日志已给出明确量级。按照相同单卡3090、同数据规模重建一条现有任务链，历史区间相加约**{mid:.2f} GPU小时**；按三主阶段Trainer实际200轮循环、无早停时的慢速情景约**{hi:.2f} GPU小时**。真正新留出或OOF的总成本仍缺设计与独立性信息，不能把历史参考当未来固定报价。配置50轮是学习率调度长度，不是训练硬上限。

| 路径 | 当前可执行性 | 最小训练结构 | 成本结论 |
| --- | --- | --- | --- |
| A 恢复已有完整OOF | 没有已核验资源；复用前轮审计，不再扩散搜索 | 若真实存在，新增训练0 | 预测来源交付/核验及人力耗时UNKNOWN；不能用旧训练内预测代替 |
| B 一次诚实留出 | 未选留出记录，患者独立性未知 | 至少1条完整任务拟合链，另有内部选择 | 历史全规模参考约{mid:.2f}小时；新留出实际UNKNOWN，不可直接拿此数保证 |
| C 完整OOF | K未选，无法确认患者分组可行 | 至少K条完整链，可能额外内层重建 | 首阶参考{mid:.2f}K小时；200轮情景{hi:.2f}K小时＋UNKNOWN开销 |

GPU价格P为UNKNOWN；租金为相应GPU小时×P，另有存储/空闲费用。没有假定两折/五折、指定学习率、训练步数或租价。

## 为什么不选A或B

现有结果只证明在反复开发的79例上有局部互补：固定0.50纠正5例、损害3例，PCV召回下降；0.10不改变任何预测。没有可靠训练外证据证明静态类别偏好稳定，也无法预测新模型会提升多少。类别专属权重尚未拟合，不能判有效或无效。

成本并非必然高到“不值得”：1.77小时级参考本身不支持断言B“太贵”；也不足以选A“值得继续”，因为没有已核验患者队列、留出安排、样本量目标、K或预算时租。当前需要先补设计和数据资格，而非立刻支付重训费用。

## C1相对G0增加的可验证价值

G0用单一全局λ，C1用四个类别分数列的λ_c并向G0收缩。C1能检验“静态、类别列相关的分支校准/偏好是否足够解释收益”，而非预设需要样本级动态门控。

λ_c作用于**所有样本的第c类分数**，并不是知道样本真实为PCV后才给它特殊权重。比如调低DeMo的wet列会同时影响真wet的纠错与假wet的损害。不同列加权后行归一化影响跨样本排序；是否能在PCV保护下获得净纠错必须用合格数据验证，不能由平均置信度或8例错误手工指定。

OOF即使构建成功，患者独立性未核实时仍只能记录级探索；4参数也不能绕过dry只有19条记录及正则化选择风险。收益预期不能直接拿79例历史+2正确外推。

## 改变当前判断所需的最小证据

1. **数据资格**：提供覆盖正式记录的可信patient/eye/visit映射及各类独立患者数；或明确只接受记录级探索的研究目标。先确认dry实际独立病例数。
2. **预测资源**：若能恢复两支完整OOF＋全链路训练/留出及选点清单，可转向低计算成本验证；目前未核验到。旧全训练模型补前向不满足。
3. **设计与样本量目标**：明确一个诚实留出或K折方案、训练内部选择安排、主要终点/最小实用改善及患者级精度要求；据此才能估独立样本数和内层重建次数。当前不替用户选择这些值。
4. **预算条件**：目标GPU、实际时租P、允许GPU小时及新增磁盘/数据保留策略；按本次日志速率再做具体报价，不需要先启动冒烟。

若A得到合格资源且病例覆盖足够，低成本对照可能值得继续；若需多轮嵌套重建而患者/dry样本仍不足，可转为暂不值得。现有证据不支持在这两个分支间武断选择。

## 本轮停止

已完成源码依赖、真实训练日志、三路径及样本可行性核算。未训练、未推理、未反向传播、未访问Test；未修改历史文件，未重新扫描项目或原图，没有选择K、学习率、融合权重、正则化或创建GPU任务。等待明确指令。
'''
write('go_no_go_recommendation.md',recommend)

reviews=[]
for path,expected in load('input_sha256.json').items():assert sha(path)==expected,path
reviews.append(dict(stage='source',passed=True,evidence='Training-only log.csv monotonic totals, ISO receipts and source dependency allowlist checked; no mixed Test logs, scans or GPU calls.'))
assert abs(sum(S[s]['total_time_seconds'] for s in S)+sum(sm.values())-cm['middle_seconds'])<1e-9
assert lo<=mid<hi
assert ev['classes']['dry_amd']==19 and ev['independent_patient_counts']=='UNKNOWN'
reviews.append(dict(stage='logic',passed=True,evidence='Stage sum verified, shared upstream counted once, paired head time not divided, old selected short steps not used as new budgets; K and heldout class counts remain unassigned.'))
assert 'C．目前无法判断' in recommend and '不是未来效果或样本量预测' in fold
reviews.append(dict(stage='uncertainty',passed=True,evidence='No new performance promise, sample size, K, price or patient independence invented; 1.77/17.68h are explicit historical reference scenarios, not fold forecast or strict bounds. Scheduler50 is not confused with Trainer200 loop.'))
save('completion_review.json',dict(time=datetime.now().astimezone().isoformat(),state='completed_stopped',decision='C',reviews=reviews,
    no_training=True,no_inference=True,no_Test=True,no_new_scan=True,no_hyperparameters_selected=True,no_new_job=True))
save('execution_log.json',dict(time=datetime.now().astimezone().isoformat(),commands=[
    'D:/python/python.exe -X utf8 '+str(P/'collect_runtime_and_dependencies.py'),
    'D:/python/python.exe -X utf8 '+str(P/'correct_unreviewed_cap_interpretation.py'),
    'D:/python/python.exe -X utf8 '+str(P/'build_cost_reports.py')],
    scope='Curated training-only source/config/log/receipt files. Known directories listed shallowly to locate stage log.csv; no new project name search or raw image scan.',
    exclusions='No seed0/seeds12 mixed full logs or Test assets opened; checkpoint directory size manifest only, no large weights loaded',
    preliminary_command_error='One rg command passed comma-separated path text as a single path and failed; replaced with direct JSON-key inspection. No source modified.',
    pre_delivery_interpretation_correction='Scheduler50 epochs initially misread as a training cap; actual Trainer200 epoch loop and optimizer LR clamp checked, current-task draft corrected before final reports. No historical file modified.',
    new_GPU_jobs=0,new_forward=0,new_backward=0,server_connections=0))
allinputs=load('input_sha256.json');allinputs[str(P/'build_cost_reports.py')]=sha(P/'build_cost_reports.py')
save('all_input_sha256.json',allinputs)
lines=['# SHA256SUMS includes inputs and new artifacts; excludes itself to avoid recursive hashing.','# INPUTS']
lines.extend(v+'  '+p for p,v in sorted(allinputs.items()))
lines.append('# NEW ARTIFACTS')
lines.extend(sha(f)+'  '+str(f) for f in sorted(P.iterdir()) if f.is_file() and f.name!='SHA256SUMS.txt')
write('SHA256SUMS.txt','\n'.join(lines)+'\n')
print(json.dumps({'state':'completed_stopped','decision':'C','historical_single_chain_GPU_hours':mid,
    'existing_cap_scenario_GPU_hours':hi,'future_exact_total':'UNKNOWN','K_selected':False,'price':'UNKNOWN'},ensure_ascii=False))
