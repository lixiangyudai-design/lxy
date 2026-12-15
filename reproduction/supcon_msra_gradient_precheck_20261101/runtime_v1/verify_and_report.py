"""Independently recheck saved gradients with NumPy; never run a model."""
from pathlib import Path
import csv,datetime,hashlib,json,shutil,zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
TASK=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def save(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

archive=HERE/'verified_gradient_delivery.zip'
assert sha(archive)=='0b1af8874398a6eb782af1813d2148d06e2dc0c132222ff1f31793237aa345d4'
target=HERE/'verified_download';target.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        dest=(target/info.filename).resolve()
        assert dest.is_relative_to(target.resolve())
        if info.is_dir():dest.mkdir(parents=True,exist_ok=True);continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with z.open(info) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
manifest=load(target/'runtime_v1/delivery_SHA256.json')
for name,h in manifest.items():assert sha(target/name)==h,name
out=target/'runtime_v1/real'
done=load(out/'completed.json');integrity=load(out/'state_integrity.json')
assert done['state']=='passed' and done['batches']==4 and done['parameter_updates']==0
assert done['optimizer_instances']==0 and done['validation_access']==done['test_access']==0
assert integrity['base_before']==integrity['base_after'] and integrity['adapter_before']==integrity['adapter_after']
assert integrity['all_parameter_grads_cleared'] and integrity['source_and_checkpoint_hashes_unchanged']
assert load(target/'runtime_v1/synthetic/passed.json')['state']=='passed'
cos=rows(out/'gradient_cosines.csv');norm=rows(out/'gradient_norms.csv');parameters=rows(out/'per_parameter_gradients.csv')
layout=[r for r in parameters if r['batch']=='1' and r['objective']=='CE' and r['loss_branch']=='0']
names=[r['parameter'] for r in layout];sizes=[int(r['numel']) for r in layout]
assert len(layout)==28 and sum(sizes)==198016
indices=np.r_[0,np.cumsum(sizes)]
with np.load(out/'gradient_vectors.npz',allow_pickle=False) as z:
    assert len(z.files)==16 and all(z[k].shape==(198016,) and np.isfinite(z[k]).all() for k in z.files)
    for row in norm:
        v=z[f"b{row['batch']}_{row['objective']}_{row['branch']}"]
        assert np.isclose(np.linalg.norm(v.astype('float64')),float(row['gradient_norm']),rtol=1e-10,atol=1e-12)
    for row in parameters:
        v=z[f"b{row['batch']}_{row['objective']}_{row['loss_branch']}"]
        i=names.index(row['parameter']);part=v[indices[i]:indices[i+1]]
        assert np.isclose(np.linalg.norm(part.astype('float64')),float(row['gradient_norm']),rtol=1e-10,atol=1e-12)
        if not row['parameter'].startswith(row['loss_branch']+'.'):assert np.count_nonzero(part)==0
    for row in cos:
        batch=row['batch'];g=row['group']
        mask=np.concatenate([np.full(n,g=='all' or name.startswith(g+'.'),dtype=bool) for name,n in zip(names,sizes)])
        a=(z[f'b{batch}_CE_0']+z[f'b{batch}_CE_1'])[mask].astype('float64')
        b=((z[f'b{batch}_SC_0']+z[f'b{batch}_SC_1'])/2)[mask].astype('float64')
        an=float(np.linalg.norm(a));bn=float(np.linalg.norm(b));dot=float(a@b)
        for key,value in [('CE_norm',an),('SC_norm',bn),('dot',dot),('cosine',dot/(an*bn)),('SC_to_CE_norm_ratio',bn/an)]:
            assert np.isclose(value,float(row[key]),rtol=1e-10,atol=1e-12),(row,key,value)
pair_rows=rows(TASK/'fixed_train_batch_pair_counts.csv')
for row in pair_rows:
    receipt=load(out/f"batch{row['historical_step']}_receipt.json")
    assert receipt['outputs_exact_with_hook'] and receipt['original_gradient_matches_aux_CE']
    for m in ['0','1']:
        meta=receipt['metadata'][m]
        assert meta['valid_anchors']==int(row['valid_contrastive_anchors'])
        assert meta['unique_records']==int(row['unique_records'])
        assert meta['directed_positive_pairs']==int(row['directed_positive_pairs'])

summary=[]
for group in ['all','0','1','0.down','0.smsa','0.up','1.down','1.smsa','1.up']:
    rr=[r for r in cos if r['group']==group];v=np.array([float(r['cosine']) for r in rr])
    ratio=np.array([float(r['SC_to_CE_norm_ratio']) for r in rr])
    summary.append(dict(group=group,batches=4,negative_cosine_batches=int((v<0).sum()),
        cosine_min=float(v.min()),cosine_median=float(np.median(v)),cosine_max=float(v.max()),
        norm_ratio_min=float(ratio.min()),norm_ratio_max=float(ratio.max())))
with (HERE/'gradient_conflict_summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
own=[r for r in parameters if r['objective']=='SC' and r['parameter'].startswith(r['loss_branch']+'.')]
assert len(own)==112 and all(r['grad_present']=='True' and float(r['gradient_norm'])>0 for r in own)
table_text='\n'.join('| '+str(i)+' | '+' | '.join(f"{float(next(r for r in cos if r['batch']==str(i) and r['group']==g)['cosine']):+.6f}" for g in ['all','0','1'])+' |' for i in range(1,5))
report=f'''## Material Passport

类型：固定训练记录、无参数更新的真实梯度预检。状态：服务器运行通过，本机独立复算通过。
完成时间：{done['time']}（北京时间）。环境：{done['gpu']}，PyTorch {done['torch_version']}。

# 结论

**监督对比损失确实能从原fc前在线CLS传到已训练MSRA。** 四个固定batch、两个模态均有有限、非零梯度，包含down、SMSA卷积/归一化和up；不是只有一个新投影头在学习。本轮没有添加投影头或新参数。

**没有观察到四个batch始终一致的整体强对抗，但确实存在局部梯度冲突。** 合并MSRA梯度余弦两正两负，范围−0.117226至+0.170999；不能概括为“没有冲突”，也不能依据四个batch判定普遍、显著或有害的冲突。

原EI、已训练MSRA的全部参数和缓冲区前后哈希一致。没有创建优化器，没有执行参数更新；不涉及验证集或Test，也没有计算新分类成绩。

# 1. 模型和样本

- 原EI基座文件SHA：`0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63`。
- 当前MSRA采用已复现历史基线的A_MSRA第147步紧凑检查点，SHA：`6eed89ed3c8b8a1e3545c8bc075c0dedbc2c85a141620f6811e618af77ec5172`。
- 只开放既有MSRA198,016参数的梯度；原EI/INT/分类头/路由冻结，所有模块eval。
- 使用预先固定的历史前4个训练batch，共32次记录出现；完整ID和标签见父目录fixed_probe_protocol.json。没有依据错分或梯度重新挑样本。
- 为隔离随机性，读取正式训练记录的排序首张CFP/OCT，使用原448确定性预处理；不是历史随机增强的重放，也不是bag均值训练。
- 第2个batch只在对比项去除1条重复完整ID；CE仍使用8行。四个batch的有效对比anchor数分别8、7、7、6。不同记录ID不等于已核实不同患者。

# 2. 对比损失的具体口径

两个原fc前在线CLS分别做FP32 L2归一化及同类不同记录对比。CFP/OCT各自计算，不强制两模态嵌入对齐。只对对比项按完整ID保留首次出现；有效anchor归约，不是作者原代码无修改复现。

温度固定0.07，仅作本轮诊断，不做搜索，不据此推荐训练超参数。没有选定lambda，没有尝试实际合并梯度更新。

方向比较使用原第二阶段CE之和，与两分支SupCon的平均：

`g_CE = grad(CE_F + CE_O)`

`g_SC = grad((SupCon_F + SupCon_O)/2)`

两模态的1/2仅影响范数尺度，不改变各自梯度余弦的正负。原完整loss的梯度与第二阶段CE梯度和在预定数值容差内一致；第一阶段CE、最终融合CE和原路由损失在当前冻结/detach配置下均无到MSRA的梯度。

# 3. 真实梯度结果

余弦为正表示局部方向有同向分量，负表示有对抗分量，接近0表示近似正交；这不是训练性能的直接预测。

| 固定batch | 全部MSRA | CFP分支 | OCT分支 |
|---|---:|---:|---:|
{table_text}

每个模态14个MSRA参数张量：4batch×2模态×14=112次SupCon自身分支梯度检查全部存在、有限且范数非零；另一模态无这条损失的参数梯度，符合两条第二阶段分支的计算路径。原冻结参数没有累积梯度，结束后所有参数grad清空。

合并g_SC/g_CE范数比范围0.406556–1.005287，说明在这一诊断温度和固定归约下，不能把SupCon当作天然微弱的项直接以任意权重加入。但本轮不从这些比值拟合lambda。

## 3.1 为什么必须报告子模块

CFP的SMSA内部在batch2余弦为−0.855613，其他三个batch分别约+0.841129、+0.767338、+0.776576。该负向batch中SMSA梯度范数比约0.082134。

OCT的SMSA内部四个batch均为正（约+0.231149至+0.543467），但OCT整体在batch1、3仍为负，说明其他参数组可以主导整体方向。不能仅看整体平均就说“SMSA没有冲突”，也不能只选一次强负余弦就说“整个MSRA始终被损害”。完整down/SMSA/up结果见gradient_conflict_summary.csv和real/gradient_cosines.csv。

# 4. 等价性、边界和不可变性

- 合成CPU检查覆盖正常正对、单例类别、完全无正对、仅重复记录正对、单记录和含其他正对的去重；无正对分支可微零、无NaN，去除的重复行在对比项中无梯度。
- 正常合成案例的loss与独立float64算术参考一致（预定rtol/atol均1e−5）。
- 4个真实batch中，挂载只读loss hook前后，最终分数、两阶段分支分数及路由输出逐值相同。没有用“改了预测接口”换取梯度连通。
- 原状态hash：`{integrity['base_before']}`，前后相同。
- 已训练MSRA状态hash：`{integrity['adapter_before']}`，前后相同。参数和缓冲区均包含在hash中。
- 关键源码和检查点文件前后SHA一致。原文件不覆盖、不重命名；只保存本任务梯度向量、标量和回执，没有下载模型大权重或图像。

# 5. 资源、独立核验和执行范围

真实模型阶段8次前向（每batch基准及hook各一次），20次autograd.grad调用，参数更新0、优化器0；CPU合成阶段另有6次梯度调用。真实阶段从started计时约{done['seconds']:.2f}秒，外层命令含导入等约22.7秒。峰值reserved={done['max_reserved_bytes']}字节，约{done['max_reserved_bytes']/2**30:.3f}GiB；allocated约{done['max_allocated_bytes']/2**30:.3f}GiB。不是训练成本承诺。

本机校验22项交付文件及压缩包SHA，读取保存的16条198,016维梯度向量，独立复算16条目标范数、448条逐参数范数、36条分组方向/幅度对比，全部通过。该本机过程未运行PyTorch或模型。

服务器使用原SDPA配置。控制台保留了xFormers未安装的提示，没有安装新依赖或更改注意力后端。源清单字段source_files_checked_before_import名称不精确：源码hash检查实际发生在导入之后、模型构造之前；本报告按真实执行顺序解释，原运行记录保留。

# 6. 可以作出的判断及停止边界

1. **通路：PASS。** 真实SupCon梯度到达已训练MSRA的内部空间模块，不是静态猜测。
2. **冲突：MIXED / LOCAL_CONFLICT_OBSERVED。** 四个batch没有持续整体同向或强对抗；有明确局部负向证据，不能声称优化目标天然一致。
3. **效果：NOT_TESTED。** 没有参数更新，不能报告mAP、召回或纠错改善；梯度非零不证明值得发表或创新成立。
4. **后续：仅具备讨论同起点、同预算CE-only与CE+SupCon受控训练的接口条件。** 当前不固定训练lambda/预算，不直接采用lambda=1，不追加PCGrad、新门控、分类头或其他模块。需单独授权并在训练前固定协议。

四个训练batch不是完整训练分布，输入为确定性单图；并未测量bag均值训练目标，未检查长期优化轨迹、类别保护或独立泛化。dry仅19条唯一训练记录、患者映射不明及79例反复开发等限制均未被本预检解决。本轮完成后停止，服务器保持开启。
'''
with (HERE/'监督对比梯度预检报告.md').open('x',encoding='utf-8') as f:f.write(report)
completion=dict(state='COMPLETED_SERVER_AND_LOCAL_VERIFIED',time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    source_review='PASS: pinned checkpoints and source; current trained originalMSRA; no val/Test records',
    logic_review='PASS: independent raw gradient vector recount; original full loss vs auxiliary CE; strict hook equivalence; no optimizer',
    unverified_information_review='PASS_WITH_LIMITS: no benefit/generalization/novelty claim; local conflict not global causality',
    decision=dict(gradient_path='PASS',conflict='MIXED_LOCAL_CONFLICT_OBSERVED',training_performance='NOT_TESTED'),
    local_verified=dict(archive_files=22,vectors=16,objective_norms=16,parameter_norms=448,group_comparisons=36),
    optimizer_instances=0,parameter_updates=0,validation_access=0,test_access=0,no_followup_training=True,
    metadata_caveat='source_files_checked_before_import name: actually checked after imports, before model construction')
save('local_completion_audit.json',completion)
save('gradient_statistics_summary.json',dict(groups=summary,all_own_SC_parameter_gradients_nonzero=True,
    runtime_completed=done,synthetic_cases=6,archive_sha256=sha(archive)))
new_files=[p for p in HERE.iterdir() if p.is_file() and p.suffix not in ['.zip'] and p.name!='FINAL_SHA256SUMS.txt']
with (HERE/'FINAL_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    f.write('\n'.join(sha(p)+'  '+p.name for p in sorted(new_files))+'\n')
print(json.dumps(dict(status=completion['state'],groups=summary,own_SC_gradients_verified=len(own),report=str(HERE/'监督对比梯度预检报告.md')),ensure_ascii=False))
