from pathlib import Path
import csv,json,hashlib,datetime,ast
H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent;D=H/'author_sources'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def text(n,s):
 with (H/n).open('x',encoding='utf-8') as f:f.write(s)
s=read(H/'remaining_summary.json');assert s['current_correct']==70 and s['errors']==9
assert s['error_counts']['A_CFP_only_correct_fusion_wrong']==3 and s['error_counts']['B_both_branches_wrong_fusion_wrong']==6 and s['error_counts']['shared_negative_margin_barrier']==4
sources=[ROOT/'nets/ei_fusion.py',ROOT/'reproduction/smsa_patch_adapter.py',R/'ei_classwise_reliability_bottleneck_audit_20261025/EI类别级可靠性瓶颈审计报告.md',R/'module_failure_cross_audit_20261101/为什么新增模块缺少收益_跨实验分析.md',R/'prototype_diagnosis_20261021/原型下降诊断与补救方案.md',R/'ei_robust_readout_mechanism_validation_20261105/机制与创新证据核验报告.md']
inputs={str(p):sha(p) for p in sources}
inputs.update(s['inputs'])
commits={tag:read(D/(tag+'_commit.json'))['sha'] for tag in ['FGDL','RIMA']}
rows=[dict(priority=1,candidate='CMSA / DualModalNonLocal',problem='Potentially inadequate class-discriminative cross-modal feature interaction before frozen class scores',source='FGDL-Fundus MICCAI2026',paper='https://papers.miccai.org/miccai-2026/0034-Paper3644.html',code='https://github.com/lxz8763/FGDL-Fundus',commit=commits['FGDL'],reviewed='Paper full PDF sections2.2,3.3 + attention_modules.py,attention_comparison.py,train.py',evidence='6/9 remaining errors both branches wrong;4 common negative margins; original INT exchanges globalCLS only',unproven='These observations do not prove missing patch interaction or semantic misalignment caused errors',interface='Two spatial maps B,C,H,W -> two same-size maps; original EI INT is projected global tokens, not these maps',cost='At C768,reduction2 static module formula9C^2+15C+1=5319937 params, not runtime instantiation',initialization='Not identity: nonzero sigmoid cross-modal weight and nonzero outputs; outer BN init overwrites nested zero scales',status='PRIORITY_FOR_DESIGN_REVIEW_ONLY; NO_GO_FOR_DIRECT_PLUGIN_OR_TRAINING'),
 dict(priority=2,candidate='RIMA labeled OT class/feature alignment',problem='Class-level cross-modal semantic discrepancy; research reserve only',source='MICCAI2025',paper='https://arxiv.org/html/2507.04999',code='https://github.com/Qinkaiyu/RIMA',commit=commits['RIMA'],reviewed='Full arXiv method + README + baseline_models_fusion.py/main.py',evidence='Same general paired ophthalmic setting; current9errors do not establish its missing-modality target',unproven='No verified transport/alignment defect in current EI;19 unique dry records may limit class matching diversity',interface='Original code Res2Net2D2048 features +3D OCT network6144 features, batch labeled transport, new projectors and attention',cost='External perturbot/ott/scvi stack and3D pretrained source, uninstalled/not downloaded; EI-adapted costUNKNOWN',initialization='No existing baseline-preserving EI initialization verified',status='NOT_PRIORITY; broad training/interface changes and overlap with already examined prototype/contrastive risks'),
 dict(priority=3,candidate='FGDL conflict-aware gradient projection',problem='Only applicable if shared-parameter objectives have measured conflicting gradients',source='MICCAI2026',paper='https://papers.miccai.org/miccai-2026/0034-Paper3644.html',code='https://github.com/lxz8763/FGDL-Fundus',commit=commits['FGDL'],reviewed='Actual project_conflicting_gradients in train.py + paper',evidence='Current original fusion scores/route inputs detached; original parameters frozen in MSRA training; previous connected-gradient/SupCon audits already exist',unproven='Cannot infer actionable gradient conflict from9forward errors or from another paper',interface='Training optimizer/gradient collection change, not forward plug-in module',cost='Would require new gradient evidence before any controlled training',initialization='Not applicable',status='NOT_PRIORITY; do not repeat earlier detach experiments or addPCGrad without new evidence')]
with (H/'问题驱动模块候选.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text('当前剩余问题与下一模块选择.md',f'''# 当前剩余问题与下一模块选择

## Material Passport
完成日期：{datetime.datetime.now().astimezone().isoformat()}。方式：当前已核验缓存的错误分解、原EI静态源码、作者论文与固定提交源码核查。没有训练、模型前向、反向、GPU任务、Test访问或参数搜索；外部代码仅下载作文本审查。

## 1. 当前两处改进的分工
MSRA：第二阶段最后Transformer block前的模态内patch空间调制，CLS/register/INT旁路保留。稳健读出：原OCT分类头之后，对同一记录逐图四类分数作固定中位数修正，均值CLS和原路由保留。两者是当前方法的两处改进，不在本报告将“两个已充分验证独立创新模块”作为既定前提。

## 2. 当前仍剩什么问题
当前70/79正确，9例错误为dry4、PCV2、wet3，no_amd0。OCT数量为单图5、双图2、三图1、四图1。因此7/9错误处于当前中位数修正的恒等区间，继续改多图实例权重无法直接影响5条单图记录。

按当前中心化稳健OCT分支分数，而不是旧均值版本重新对齐分解：

|现象|数量|能支持的判断|不能支持的判断|
|---|---:|---|---|
|CFP分支对、OCT分支错，融合仍错|3|仍有未转化为最终纠错的分支互补信息|不能据真类知道应相信CFP，不能直接手工调权|
|CFP与OCT两分支都错|6|仅筛选一个当前分支不足以处理全部错误|不代表特征完全没有信息，也不代表所有融合形式都无解|
|上述错误中，两路真类对同一竞争类的分数都更低|4|固定两头、非负且四类共享的模态标量权重无法修正该类间比较|不限制类别专属、非线性读出或新表征；也不证明新方法必有效|

3条未利用CFP正确证据的记录为dry4671-l、PCV4713-l、wet4722-r，OCT路由分别约0.9934、0.9124、0.9826。其余6条完整保留在当前9例错误与分支证据.csv。真实标签仅用于事后分组，没有生成新路由规则。两分支都已经受INT跨模态条件影响，不应叫作完全独立的单模态证据。

**优先研究问题：分类分数产生之前，两模态特征是否缺乏足够的疾病判别性，或者已有互补信息是否没有进入有效的类别读出。** 这是由剩余错误定位到的研究层级，不是已证明的唯一根因。6条双分支错不能区分表征不可分与原分类头边界不合适；3条CFP独有正确又保留了可靠性利用问题。故不能将全部9条统一归因于“融合不充分”。

## 3. 为什么不继续优先找池化、标量门控或新分类头
已有ABMIL、NKM、低秩融合、新DeMo读出、原型直接分类及微调控制有完整记录。不同方法失败原因不同：有的整体替换成熟决策路径，有的只重分配已有证据，有的训练仍处warmup，有的CE-only也导致dry/PCV边界退化。不能说所有原论文无效，也不能当作所有注意力/原型必然无效。

但当前4条共同负边际约束为一项明确反证：若Δ_CFP<0且Δ_OCT<0，则任意非负类共享权重的w_CFPΔ_CFP+w_OCTΔ_OCT仍<0。继续找同类标量门控不能解决这些记录。这里未搜索任何权重。

## 4. 一个优先候选：CMSA，先审查，不直接训练

来源：[Liu等，Addressing Gradient Conflicts in Multimodal Fundus Disease Recognition with Fusion-Guided Learning，MICCAI2026](https://papers.miccai.org/miccai-2026/0034-Paper3644.html)。论文含CMSA、FGDL及LoosePair多个组件；CMSA并非其全部方法。作者在MMC-AMD和GAMMA上研究CFP+OCT，论文第2.2节说明模态内Non-local及双向跨模态注意力，表2提供相应组件消融；该结果不能直接移作当前EI效果。作者代码：[FGDL-Fundus](https://github.com/lxz8763/FGDL-Fundus)，固定提交 `{commits['FGDL']}`。

实际模块为 `models/attention_modules.py::DualModalNonLocal`（约129—215行），不是仅按名字找来的泛化建议：两张 `[B,C,H,W]` 特征图分别经模态内Non-local，投影后以一模态为Q、另一模态为K/V做双向注意力，再返回两张同形状特征图。实际调用在 `models/attention_comparison.py::DualBranchFusionResNet.forward` 的分类池化前。

它与当前两处改进的职责不同：MSRA主要在各自分支内调制patch；稳健读出处理同记录多OCT的已生成分数；CMSA候选要研究的是分类前两模态空间特征之间的语义交互。EI已有INT，真实区别是其74—90行只取第一阶段全局CLS并MLP投影为对侧prompt，而CMSA使用空间token间交互；**这只是接口/功能差异，不证明EI缺少局部病灶对应或CMSA能纠正6例。** DINO本身也有全局自注意力，因此论文针对CNN的动机不能原样搬到EI。

### 代码审查已发现的阻断
1. 它不是可直接替换INT的模块：INT入口是全局token，CMSA要两张空间特征图。必须明确真实patch层级、CLS/register/INT保留方式，不能把全局CLS随意reshape成空间图。
2. 原EI第二阶段逐模态顺序执行。若要在相同层双向交互，需要同时取得两路中间特征；原样模块不能靠单一路径hook自然完成这一点，接入复杂度不能隐瞒。
3. 原版并非轻量到可以忽略：按默认reduction2和C768静态逐层计数，Non-local、两路编码、MHA和融合的参数公式为 `9*C*C+15*C+1`，即5,319,937。**这是源码静态公式核算，未实例化实测。** 相对当前198,016参数MSRA明显更大，不能宣传为已验证的轻量即插即用。空间注意力还随patch数平方增长；当前运行时间/显存UNKNOWN。
4. 初始化不保持原基线：cross_modal_weight初值0.3经sigmoid约0.574，原融合输出也不为0。外层初始化遍历BN置1，甚至覆盖嵌套NonLocal原先设0的BN缩放。直接接入将训练前改变原输出，重复以前破坏成熟分类路径的风险。
5. 模块自身只导入torch，未要求新预训练；但其作者完整ResNet训练系统与当前DINO-EI不同。无需换骨干不等于已经兼容；完整方案的新增损失、LoosePair与梯度投影均不在本次候选接入范围。

**排序第一仅指值得进一步做有界接入与功能差异审查，不是模块适用性通过。当前原版直接接入/训练为NO-GO。** 若后续审查无法在保留原基线数值和明确参数预算下实现，或发现其只重复INT功能，就停止。不得为了凑第三模块先加再解释。

## 5. 另两条公开方法为什么不优先
RIMA：[Yu等，MICCAI2025](https://arxiv.org/html/2507.04999)，[作者实现](https://github.com/Qinkaiyu/RIMA)，固定提交 `{commits['RIMA']}`。其类内有标签OT、跨模态软原型与非对称融合面向不完整模态。核查 `baseline_models_fusion.py` 117行以后的训练分支，确实按训练标签分组、求运输并匹配特征；原版采用2048维2D特征和6144维3D OCT特征，README还要求额外OT栈与3D预训练。当前任务不缺模态，也没有证实运输错配；19条唯一dry对类内多样性有限。故作为语义约束文献储备，不直接迁移，也不把旧原型直接分类失败等同于其方法无效。

FGDL梯度投影：同一2026论文的另一组件，作者 `train.py::project_conflicting_gradients` 按共享参数梯度内积判负再投影。当前EI最终分数detach、原参数冻结，历史已做连接梯度与SupCon审计。不能从9条前向错分推出必须PCGrad，也不能自动删除detach重做。没有新的有效共享梯度冲突证据就不列为优先模块。

定向检索还覆盖不确定性融合、表征解耦、视觉语言对齐；仅有论文摘要/不同任务不能代替当前代码兼容性，不将这些泛化方向列作额外待训练模块。没有安装依赖、下载模型权重或运行外部代码。

## 6. 最小的下一步与明确停止条件
先只做CMSA设计/接口资格审查：核对现有patch缓存来源和真实可取层级，辨别它相对原INT能提供什么新交互；评估保持原输出的初始化是否可行、实际新增参数是否可控。没有资格就停止，不先训练。

同时，若最终要把问题进一步归因到特征，须区分“现有缓存有判别信息而旧头未利用”与“当前表示确实缺信息”。现有9例分数本身不足以完成这一区分，不得把它们直接当作局部病灶对齐缺陷的证明。不能按这9例真类选择交互、阈值或图像。

当前最终判断：**优先问题定位到分类前的判别特征/读出，CMSA是一个有真实论文和代码、可审查的对应候选；尚无已通过直接接入与有效性门槛的第三模块。** 已有MSRA＋稳健读出保持原样，不重训、不新增模块、不访问Test。到此停止。
''')
save('static_CMSA_cost.json',dict(status='STATIC_FORMULA_ONLY_NOT_INSTANTIATED',source=str(D/'FGDL__models__attention_modules.py'),sha256=sha(D/'FGDL__models__attention_modules.py'),C=768,reduction=2,nonlocal_two=4*768**2+4*768,encoders_two=768**2+3*768,multihead_attention=768**2+2*768,fusion_two=3*768**2+6*768,scalar=1,total=9*768**2+15*768+1,default_sigmoid_scalar=0.574442516811659,identity_initialization=False,extra_module_dependency='torch only, static source observation',GPU_runtime='UNKNOWN',memory='UNKNOWN',EI_compatibility='NOT_VERIFIED_NO_RUNTIME'))
save('source_SHA256.json',inputs)
save('execution_and_review.json',dict(state='READONLY_PROBLEM_AND_AUTHOR_CODE_SEARCH_COMPLETE',current_errors=s,source_hashes=inputs,author_commits=commits,steps=['Read prior authoritative method/negative experiment audits','Reconstruct current9 errors with current corrected OCT scores, not historical mean variants','Targeted primary-paper/web search for representation, semantic interaction, uncertainty and gradient methods','Download small author code pinned to specific commits; extract fullFGDL paper text, inspect actual CMSA/calling point andRIMA training transport code','Save all errors, candidate comparison, static costs, conditions and limitations'],source_review='PASS: exact same79 IDs/labels/model outputs; source and pinned author code documented',logic_review='PASS:6both wrong not interpreted as6impossible;4common-negative boundary separately established; phenotype not inferred',unsupported_review='PASS: NO trained candidate, NO novelty/generalization/clinical conclusion, no claimed runtime compatibility',local_model_forward=0,external_code_execution=0,training=0,GPU_tasks=0,Test_access=False,next='STOP; CMSA design/interface review only if next authorized, not training'))
assert all(sha(p)==s for p,s in inputs.items())
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(H.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+str(p.relative_to(H))+'\n')
 for p,d in inputs.items():f.write(d+'  INPUT:'+p+'\n')
print(json.dumps(dict(state='REPORT_SAVED',primary_candidate='CMSA_design_review_only',direct_plugin='NO_GO',remaining_errors=9,training=0,inference=0),ensure_ascii=False))
