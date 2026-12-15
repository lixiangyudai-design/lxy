from pathlib import Path
import datetime,hashlib,json
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;R=ROOT/'reproduction'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def text(n,x):
 with (H/n).open('x',encoding='utf-8') as f:f.write(x)
q=read(H/'probe_result.json');s=read(H/'source_manifest.json')
assert q['author_module']['actual_params']==5319937 and q['adapter_prototype']['actual_params']==236097
assert q['adapter_prototype']['identity']['max_abs_error']==0 and q['frozen_new_probe_states']['all_unchanged']
sources=[ROOT/'nets/backbones/backbones.py',ROOT/'nets/dinov2/layers/patch_embed.py',ROOT/'nets/dinov2/models/vision_transformer.py',ROOT/'nets/ei_fusion.py',R/'smsa_patch_adapter.py',R/'ei_oct_centered_median_live_verify_20261104/integration_helpers.py']
contract=dict(status='DESIGN_CONTRACT_ONLY_NOT_IMPLEMENTED_OR_RUN_IN_REAL_EI',scope='No permanent original-source or original-weight edits; independent replay controller and temporary hooks only',
 insertion='After existing MSRA patch update, immediately before final Transformer block; never patch-only after last block/norm',
 spatial_provenance=dict(config_image_size=[448,448],constructor_patch_size=[14,14],conv_kernel_and_stride=[14,14],grid=[32,32],flatten_order='Conv2d output spatial flatten then transpose, recovered by exact inverse transpose/reshape',prefix='CLS plus actual4 registers, preserved',suffix='original1INT prompt, preserved'),
 existing_global_INT='Keep original first-stage sorted-first OCT and original projected CLS prompts; no CLS-to-spatial fabrication',
 possible_synchronization='Capture both original branches pre-final-block input AFTER existing MSRA during frozen original forwards. Pair captured patches, apply isolated operator, replay only existing final blocks + norm + fc with unchanged weights. This is a proposed explicit replay, not a completed refactor or claimed equivalent implementation.',
 alternative='An explicit joint staging forward could also work, but would need same numerical equivalence proof; do not silently reorder/rewrite original functions',
 multi_OCT_policy=dict(status='PROPOSED_BASELINE_ANCHORED_EXTENSION_NOT_RUNTIME_VERIFIED',first_stage_OCT='Always original sorted-first candidate0',CFP_prefinal='Fixed CFP tokens from original anchor context',OCT_prefinal='Each candidate reconstructed under original anchor INT context',CFP_output='Retain ONLY candidate0 pair output forCFP; do not average the candidate-conditioned CFP outputs',OCT_outputs='Use every candidate OCT output with the same fixed pre-CMSA CFP input; do not substitute cachedpostnorm CLS for modified features',router='Original router with anchorCFP CLS and all-candidate mean OCT CLS, no new router',robust_readout='Original fixed centered score median rule on the new per-view scores; mean feature remains forroute',note='This extends author single-pair CMSA to an anchored OCT bag. It is not a paper-verified multi-image policy, not anatomical alignment proof, and must be explicitly reported.'),
 real_pass_conditions=['Same actual seed0 EI+MSRA state hash and all source/adapter hashes before loading','Control path withoutCMSA exactly reproduces current original single/mean and current median outputs','Zero-up path exactly equals control, ideally all79records and all134views, no relaxed tolerance','Original first-stage/INT and pre-final MSRA capture unchanged, original parameters/buffers unchanged','CLS after replay, classifier inputs and outputs, anchorCFP/route and median all aligned','No postnorm-old/new-feature mixture, no other-candidate CFP leakage into anchor output','No optimizer/backward/Test/parameter update; measure current real BF16 and execution cost'],
 training_gates_not_completed=['Feature usefulness / whether CMSA addresses remaining mistakes','Gradient path through frozen final block to new operator; original final score detach is still present','Zero-up first inner gradient expected0; later effective inner gradient is not checked in this turn','New BN eval/training policy must be explicitly fixed; per-candidate repetition must not silently update old buffers','Matched controls for extra parameter capacity and extra train budget before efficacy claim'],
 no_current_training_authorization=True,no_current_real_model_execution=True,next='Real frozen replay can be proposed separately; current task stops at isolated interface audit')
save('ei_integration_contract.json',contract)
text('CMSA零训练接口审查报告.md',f'''# CMSA零训练接口审查报告

## Material Passport
完成时间：{datetime.datetime.now().astimezone().isoformat()}。执行内容：本地原EI与固定作者源码审查、CPU FP32合成输入的独立模块测试；没有训练、反向、优化器、模型参数更新、原EI前向、真实图像/标签、Test访问或GPU任务。

**结论：空间接口可恢复；原版CMSA不适合直接接入；一个固定64维独立适配原型通过形状、有限性和严格恒等初始化检查。完整EI接入与有效性仍未验证，因此不进入训练。**

## 1. 真正能使用的空间输入
本地实际 `nets/backbones/backbones.py` 通过vendored DINO构造 `vit_base(patch_size=14,num_register_tokens=4)`。`nets/dinov2/layers/patch_embed.py` 的Conv2d kernel和stride均为14，按实际卷积输出空间flatten后转置。448×448输入对应真实32×32网格，1024个patch；这个网格来自卷积定义和输入尺寸，不是凭token数猜平方根。

原INT依旧只取第一阶段CLS，输入输出每路[B,1,768]。CMSA因此不能作为原INT的原位替代。本轮目标改为第二阶段真实patch接口：5个前缀token（CLS+4register）、1024个patch、末尾原1个INT提示，共1030个token；MSRA代码明确在最后block前仅更新patch。

原分类头只读最终CLS。若将CMSA放在最后block/norm之后并仅改变patch，CLS保持原样，原头没有收到任何改变，不能实现所需分类作用。合成token重建也确认该布局事实。可研究位置是**原MSRA之后、最后一个Transformer block之前**，随后仍让原block将patch信息汇入CLS。

## 2. 原版作者模块的实测
固定作者提交及文件SHA复用前轮已审查来源；本轮验证其顶层只有imports/classes/functions后，在隔离CPU进程中实例化，没有运行训练脚本。

|项|结果|
|---|---|
|实际总参数|5,319,937，与前轮静态计数一致|
|输入/输出|两路[1,768,32,32]，输出形状相同且有限|
|MHA|384维、6头|
|初始化是否等于输入|否；合成OCT最大绝对差{q['author_module']['initialization']['OCT_max_abs']:.6f}、CFP为{q['author_module']['initialization']['CFP_max_abs']:.6f}|
|默认0.3经sigmoid后的有效系数|{q['author_module']['actual_sigmoid_weight']:.9f}，并非0.3|

这些差值是固定随机合成特征上的运算检查，不是患者图像、logits差或分类退化指标。原版外层BN初始化会覆盖内部Non-local原先的零缩放，不能依赖嵌套零初始化来保护原模型。

## 3. 单一64维独立适配原型
没有宽度扫描，固定64是沿用当前MSRA的工程宽度。两路分别非仿射LN→Linear768到64→作者CMSA核心；对核心输出减去其低维输入，仅将CMSA低维增量经Linear64到768返回patch残差。两路升维weight和bias均为0初始化。

这只是为审查接入而写的独立适配原型，不是作者完整CMSA模型，也尚未注册到EI。没有新增分类头、路由、损失或其他模块。

|组成|实际参数|
|---|---:|
|两路降维|98,432|
|64维作者CMSA核心|37,825|
|两路升维|99,840|
|合计|236,097|

在[1,1030,768]合成token上，OCT和CFP的输出均与各自输入逐值相等，最大误差0；patch→空间→patch还原精确，CLS、4个register和INT提示保持原值。所有探测模块均eval，参数和BN缓冲区前后状态hash一致，grad均None；CPU随机状态保持。没有保存模型权重。

该原型解决的是参数规模与初始化形状问题。**零升维使初始输出相同是构造性质，不能证明训练后有用。** 未做反向和梯度检查；未来首步内部梯度为0是零升维的预期现象，后续是否能有效学习需要另行核验。

CPU单次原版前向约{q['author_module']['one_forward_seconds']:.4f}秒、原型约{q['adapter_prototype']['one_forward_seconds']:.4f}秒，均为B1 FP32合成计算。不能把它换算为真实EI的FPS或CUDA显存；真实BF16、batch8与端到端代价NOT_RUN。

## 4. 同步与多OCT数据流：尚需真实核验
原EI逐模态执行全部第二阶段block，不能直接在一个分支hook里假定另一个同层特征已经就绪。设计上可在原冻结前向中捕获两路MSRA后的最后block输入，用独立控制器同步交互，再重放原最后block、norm、分类头及原路由；不改原源码或权重。此方案保存于ei_integration_contract.json，**目前只有设计，没有在完整EI中执行**。

双向CMSA另有多图问题：保持合成CFP不变、替换合成OCT后，作者模块CFP输出确实变化，最大绝对差{q['multi_OCT_dependency']['CFP_max_abs']:.6f}，相对L2约{q['multi_OCT_dependency']['CFP_relative_L2']:.6f}。因此不能把不同候选OCT产生的CFP输出随意混在一起，又声称保留了原来唯一CFP读出。

提出一个沿用原锚定规则的最小待验证合同：第一阶段仍为排序首张OCT；CFP最终输出只保留候选0配对结果；额外OCT都与固定的锚定上下文CFP pre-CMSA特征交互；不平均不同候选产生的CFP输出。原路由仍接锚定CFP CLS和全OCT均值CLS，稳健分数规则不变。这是针对作者单对图像模块的多OCT扩展设想，不是原论文已经验证的机制，也不是本轮已经通过的真实数据流。

下一关必须在原冻结模型上验证控制路径和零升维路径均精确复现已有单图、均值和稳健读出，核对实际INT/MSRA/分类头/route、buffer及原权重不变。不能只用本次合成恒等结果跳过这关。

## 5. 证据等级与停止
|门槛|状态|
|---|---|
|真实源码与空间网格来源|PASS_STATIC|
|原版模块CPU形状和有限性|PASS_SYNTHETIC|
|原版初始化保护基线|FAIL，不直接接入|
|固定64维原型参数及合成恒等|PASS_SYNTHETIC|
|完整EI同步/多OCT接入与BF16数值等价|NOT_RUN|
|梯度、训练、分类收益及创新有效性|NOT_RUN|

服务器旧SSH会话在本轮一次源码只读查询时返回“SSH session not active”。随后使用本地实际vendored源码完成网格审查，没有重新认证、启动服务器任务或假称真实模型已核验。连接失效不表示训练失败；本轮没有训练任务。

初版脚本在解析阶段有一个多余括号，未执行任何模块；原失败源码和修正说明保留。修正不改变固定协议，实际合成测试执行1次成功。所有读取的原源码SHA前后相同。

最终：`ISOLATED_INTERFACE_PASS`、`FULL_EI_NOT_VERIFIED`、`NO_TRAINING`。完整接入在设计上有明确路径，但不能宣称已兼容或已解决剩余9例。现有MSRA及稳健读出均保持原样，到此停止。
''')
save('execution_log.json',dict(state='LOCAL_SYNTHETIC_INTERFACE_AUDIT_COMPLETE',time=datetime.datetime.now().astimezone().isoformat(),actual_commands=['D:/python/python.exe probe.py (attempt1 parser error, no module executed)','D:/python/python.exe probe.py (corrected parser only, successful isolated synthetic execution)','D:/python/python.exe write_report.py'],source_paths=[str(p) for p in sources],source_manifest='source_manifest.json',remote_readonly_query='Existing90140 bridge queried exactDINO source paths; returnedSSH session not active, no server result obtained',local_only_after_connection_failure=True,external_source_execution='Audited CMSA class only, CPU; never author train.py',torch=q['torch'],synthesis='CPU FP32 fixed seeded tensors, no images/labels',prepared_only='ei_integration_contract.json; no actual real EI replay',not_run=q['not_run'],training_updates=0,optimizer_instances=0,backward=0,Test_access=False,original_source_or_checkpoint_writes=0,next='STOP; no autonomous full model inference or training'))
save('三级串行自审.json',dict(state='PASS_WITH_EXPLICIT_NOT_RUN',reviews=[dict(stage='信源',result='PASS',evidence='Pinned author file unchanged; actual local vendored patch embedding confirms14stride/32grid and4registers; original sourceSHA all unchanged. Current server inference not available/not claimed.'),dict(stage='逻辑',result='PASS',evidence='Measured actual parameter counts, output shapes, exact zero-up identity and candidate dependency. Post-final patch changes cannot reach original CLS head. MultiOCT anchor policy is explicit design only.'),dict(stage='未证实信息',result='PASS',evidence='No effect, novelty, pathology, calibrated confidence or real-model compatibility claim. New236097 parameters belong to isolated probe, original EI unchanged. CPU timing not GPU FPS. No gradients or training tested.')],original_model_parameter_additions=0,training=0,real_EI_forward=0,no_Test=True))
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v['before']==v['after'] for p,v in s.items())
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(H.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
 for p,v in s.items():f.write(v['before']+'  INPUT:'+p+'\n')
print(json.dumps(dict(state='REPORT_SAVED',isolated_params=236097,synthetic_identity=True,real_EI='NOT_RUN',training=0),ensure_ascii=False))
