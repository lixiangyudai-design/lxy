"""Independent NumPy replay and evidence assembly; no torch or model evaluation."""
from pathlib import Path
import csv,datetime,hashlib,json,math
import numpy as np
O=Path(__file__).resolve().parent;R=O/'runtime'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(name,text):
    with (O/name).open('x',encoding='utf-8') as f:f.write(text)
def jput(name,obj):put(name,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def table(name,rows):
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
c=read(R/'completed.json');protocol=read(O/'protocol.json');manifest=read(O/'input_manifest.json')
assert not (R/'failed.json').exists()
checks=[]
for f,h in manifest.items():
    actual=sha(Path(f));assert actual==h,f;checks.append(dict(path=f,sha256_before=h,sha256_after=actual,unchanged=True))
table('protected_input_SHA256.csv',checks)
with np.load(R/'nontrivial_small_fixture.npz',allow_pickle=False) as a:z={k:a[k].copy() for k in a.files}
def mlp(x,i,branch):
    k=f'psi.blocks.{i}.{branch}.layers.'
    return np.maximum(x@z[k+'0.weight'].T+z[k+'0.bias'],0)@z[k+'2.weight'].T+z[k+'2.bias']
def block(x,i,inv=False):
    mask=z[f'psi.blocks.{i}.mask'];a=x[...,mask];b=x[...,~mask]
    if inv:b=b-mlp(a,i,'G');a=a-mlp(b,i,'F')
    else:a=a+mlp(b,i,'F');b=b+mlp(a,i,'G')
    y=np.empty_like(x);y[...,mask]=a;y[...,~mask]=b;return y
encoded=block(block(z['x'],0),1);recovered=block(block(encoded,1,True),0,True)
out=block(block(encoded.mean(1),1,True),0,True)
num_error=float(abs(out-z['output']).max());inv_error=float(abs(recovered-z['x']).max())
assert num_error<1e-12 and inv_error<1e-12
jput('independent_numpy_check.json',dict(torch_imported=False,fixture='nontrivial author random state, small dimension8',output_max_abs_error=num_error,inverse_max_abs_error=inv_error,passed=True))
g=list(csv.DictReader((R/'gradient_checks.csv').open(encoding='utf-8-sig')));summaries=[]
for key in sorted({(a['test'],a['dtype']) for a in g}):
    rows=[a for a in g if (a['test'],a['dtype'])==key and a['parameter']!='INPUT']
    def norm(sub):return math.sqrt(sum(float(a['norm'])**2 for a in sub if a['norm']))
    summaries.append(dict(test=key[0],dtype=key[1],parameter_gradient_norm=norm(rows),output_weight_gradient_norm=norm([a for a in rows if a['parameter'].endswith('layers.2.weight')]),hidden_layer_gradient_norm=norm([a for a in rows if '.layers.0.' in a['parameter']]),absent_parameter_gradients=sum(a['present']=='False' for a in rows)))
table('gradient_summary.csv',summaries)
tests=list(csv.DictReader((R/'synthetic_checks.csv').open(encoding='utf-8-sig')))
def maximum(dtype,k):return max(float(a[k]) for a in tests if a['dtype']==dtype)
realnorm=next(a['output_weight_gradient_norm'] for a in summaries if a['test']=='historical_real_identity_init' and a['dtype']=='torch.float64')
report=f'''# NKM工程修复与零训练复核报告

## Material Passport

- 类型：代码工程修复/可复核性核验；执行者：主智能体独立串行。
- 完成时间：{c['time']}。
- 状态：**PASSED_LOCAL_ZERO_TRAIN_REPAIR**；仅通过局部接口门槛，未批准或执行训练。
- 原始依据：QUANNs官方NKM，固定提交`{protocol['author_commit']}`；旧审计路径见input_manifest.json。新文件不覆盖旧实现、旧缓存或EI。

## 1. 这一步完成了什么

新模块`nkm_pool.py`只做四项适配，保留两块可逆耦合及768→384/384→128→384结构，参数仍为395,264。

| 项目 | 原作者行为 | 本独立适配 |
|---|---|---|
| 变长集合 | 无效位置置零后除以补齐长度 | 先选本记录有效实例，再沿真实实例维求均值 |
| 拆分掩码 | 普通Tensor，不在state_dict | 2个持久buffer，随state_dict保存 |
| K=1 | 通过正变换及逆变换，有浮点误差 | 直接返回唯一CLS，任意psi状态均严格旁路 |
| 初始化 | 随机F/G，不能复现均值 | 保持F/G首层随机，只将末层权重和偏置置零，psi初始恒等 |

仍是`psi逆(mean_i psi(h_i))`，没有引入第二模块、外部残差分类分支、注意力权重、额外损失或门控。

这属于对已有NKM的工程适配，**不能因此声称原创聚合机制或论文创新成立**。

## 2. 为什么均值初始化后仍能有梯度

若F(u)=W2·ReLU(W1u+b1)+b2，W2=b2=0，则F=0，耦合变换psi为恒等，聚合等于均值。首层非线性基函数并未被清零，末层权重对输出的导数可以包含`mean ReLU(W1h_i+b1) - ReLU(W1 mean(h_i)+b1)`，多图情况下不必为零。

这解释了“初始输出等于均值”与“末层有可学习梯度”可以同时成立，但不保证每个数据集或每个batch都提供有效梯度。

初始首层梯度为零，因为它前面的末层权重为零；初始末层可启动并不等于已经实测首层在训练后启动。本轮没有训练更新，不作后续学习效果的承诺。

## 3. 固定测试与结果

运行`D:/python/python.exe verify_repair.py`，CPU PyTorch `{c['torch_version']}`；核心探针耗时{c['elapsed_seconds']:.6f}秒，仅代表此本地测试，不是训练成本。

- 输入`[B,K,768]`、布尔mask`[B,K]`，输出`[B,768]`。
- FP32/FP64、K=1/2/3/5/6：初始化输出与逐记录`torch.stack(CLS).mean(0)`全部逐值相同，最大差为0。
- 变长K=[1,2,3,6]分别补齐、改变padding值（包括NaN）、加长padding、更换同批记录：初始化状态及原作者随机非恒等状态均逐值不变，最大差0。
- 单图在初始化和非恒等状态都直接返回原CLS，最大差0；空集合、非布尔mask、错误维度被明确拒绝。
- 参数实际395,264、16个参数张量；拆分mask为2个持久bool buffer，不计入可训练参数量。构造模块前后CPU RNG一致；没有动CUDA RNG。

## 4. 非恒等状态复核，避免只测“全零变换”

另建测试对象，载入作者随机F/G及同一拆分mask，未训练、未优化；目的只是验证一般非恒等变换和保存行为。

| 项目 | FP32最大绝对误差 | FP64最大绝对误差 |
|---|---:|---:|
| psi逆(psi(x)) | {maximum('torch.float32','nontrivial_inverse_max_abs'):.12g} | {maximum('torch.float64','nontrivial_inverse_max_abs'):.12g} |
| psi(psi逆(x)) | {maximum('torch.float32','nontrivial_reverse_inverse_max_abs'):.12g} | {maximum('torch.float64','nontrivial_reverse_inverse_max_abs'):.12g} |
| 对齐作者参数与mask后的原NKM无补齐输出 | {maximum('torch.float32','nontrivial_vs_author_max_abs'):.12g} | {maximum('torch.float64','nontrivial_vs_author_max_abs'):.12g} |
| 候选图像倒序后输出差 | {maximum('torch.float32','permutation_max_abs'):.12g} | {maximum('torch.float64','permutation_max_abs'):.12g} |

按预先固定FP32 1e-5、FP64 1e-12比较，非恒等数值检查通过；没有把有误差的运算标为逐位相同。与作者输出的微差可能来自逐记录与批量Linear的计算路径，不能据此声称具有分类差异。

序列化采用非恒等模型，使用不同构造种子的新对象，严格加载参数与buffer后，完整state哈希一致、输出逐值一致，最大差0；不再依赖重置种子来重建拆分。测试只在BytesIO保存临时状态，未保存训练检查点。

## 5. 梯度结果

- 合成768维K=3和历史真实多图缓存：初始末层梯度有限且非零；真实FP64末层权重总梯度范数为{realnorm:.12g}。
- 所有初始首层梯度严格为0，符合末层零初始化推导，已在CSV逐张量记录。
- 纯单图输入明确旁路，16个NKM参数梯度均为None；输入梯度存在。单图不会为本聚合器提供学习信号，这是数学性质，不是故障。
- 8维缩小但同耦合结构，在恒等初始化和作者非恒等状态分别对输入及全部参数做有限差分gradcheck，均通过。768维不是逐参数数值差分，而是解析梯度检查。
- 梯度由固定、标签无关的输出线性函数产生。没有使用验证标签、分类损失或训练优化器；没有声称已验证EI实际损失到NKM的完整链路。

见`runtime/gradient_checks.csv`及`gradient_summary.csv`。使用autograd.grad进行梯度诊断，无参数更新；不能把该结果描述成“没有任何反向求导”。

## 6. 历史真实特征核对

只读`{protocol['val_features']}`中的ids、features、candidate_counts、offsets；未解码labels或分类输出。该缓存已与历史SHA回执核对一致。

- 79条唯一记录、134个768维CLS、42条单图、37条多图；offset与计数一致。
- FP32/FP64下79条记录初始聚合结果与上述均值参考逐值相同；42条单图在非恒等状态仍严格恒等。
- 历史缓存来自2026-10-25布局一致性运行，checkpoint SHA为`{protocol['historical_feature_checkpoint']}`。它不是2026-10-31更新权重的CLS；本轮未将其冒充当前EI特征，未混入其他版本的特征或logits。
- 特征级初始化相同不等于已经实测当前EI最终logits或69/79结果复现。本轮未运行分类头、路由、原骨干或EI前向；没有产生新mAP、Accuracy或纠错结论。

## 7. 独立复核与原文件保护

NumPy独立实现小型非恒等fixture的MLP、正逆耦合和池化，输出差{num_error:.12g}，逆误差{inv_error:.12g}。独立脚本不导入torch。所有{len(manifest)}项受保护输入前后SHA相同，含作者原码、既有报告、EI、MSRA、缓存和本轮固定测试源码。

本轮没有安装依赖、下载权重、连接服务器、启动GPU、访问Test、创建优化器、训练或更新原模型。仅构造隔离的随机/零初始化测试模型及进行状态加载复核。未推进其他模块。

## 8. 下一道门槛与停止结论

**局部工程修复通过，尚不能直接宣称可以安全训练。** 最低成本的下一步是当前EI的只读集成核验：

1. 确认当前真实检查点及相应逐图CLS，不复用旧权重CLS冒充当前版本。
2. 在独立入口替换第二阶段OCT聚合，原INT、MSRA、头和路由保持原逻辑；初始化特征及最终logits都须复现当前均值基线，原状态哈希不变。
3. 检查真正采用的任务损失到NKM参数的梯度。静态原EI `route_feature.detach()`及`out_scores.detach()`意味着最终融合CE不能直接回传池化器；第二阶段OCT辅助分类损失是现有可用通路。不能把本轮标签无关梯度当成这项已完成。
4. 若未来使用CUDA/BF16，必须在该精度/实际布局下核验，CPU通过不能替代它。

以上均未执行。没有固定/启动新训练组、训练预算或超参数搜索。是否训练仍待后续明确指令；本轮完成后停止。NKM尚未证明优于均值池化，也未证明构成独立创新。
'''
put('NKM工程修复与零训练复核报告.md',report)
jput('execution_log.json',dict(primary_command='CUDA_VISIBLE_DEVICES=""; D:/python/python.exe verify_repair.py',exit_code=0,started=read(R/'started.json'),completed=c['time'],elapsed_seconds=c['elapsed_seconds'],independent_command='D:/python/python.exe finalize_audit.py',source_commit=protocol['author_commit'],read_input_files=list(manifest),runtime_outputs=[str(f.relative_to(O)) for f in sorted(R.iterdir()) if f.is_file()],no_original_EI_import=True,no_server_connection=True,optimizer_steps=0,classification_metrics=False,Test_access=0,other_modules_advanced=False,stop_reason='Local NKM repair and zero-train checks complete; current-EI integration not executed'))
jput('completion_and_serial_review.json',dict(state='LOCAL_REPAIR_PASSED',reviewer='main agent serial',source_review='PASS exact pinned author origin; original source hashes unchanged; historical cache version disclosed',logic_review='PASS zero output layers give mean and nonzero multiview output-weight gradients; singletons bypass; padding/serialization tested in nontrivial state; no optimizer',unsupported_claims_review='PASS no classification gain, full EI equivalence, BF16 support or novelty claim; initial hidden zero is not called failure; no post-update hidden-gradient claim',independent_replay_passed=True,original_inputs_unchanged=True,training='NOT_RUN',EI_integration='NOT_RUN',stopped=True))
files=[f for f in O.rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt']
put('SHA256SUMS.txt','\n'.join(f'{sha(f)}  {f.relative_to(O).as_posix()}' for f in sorted(files))+'\n\n# Protected inputs\n'+'\n'.join(f'{h}  {f}' for f,h in manifest.items())+'\n')
print(json.dumps(dict(report='NKM工程修复与零训练复核报告.md',independent_numpy_max_abs=num_error,protected_inputs=len(manifest),decision='Local repair PASS; current EI integration and training NOT_RUN')))
