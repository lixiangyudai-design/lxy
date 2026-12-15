"""Write an evidence-based report only after real outputs pass verification."""
from pathlib import Path
import json,csv,hashlib
H=Path(__file__).resolve().parent;D=H/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
p=read(D/'precheck.json');done=read(D/'completed.json');local=read(H/'local_verification.json')
assert p['state']=='PASS_ORIGINAL_EI_NO_MSRA_FIT488_ZERO_UPDATE'
assert p['MSRA_enabled'] is False and p['MSRA_modules_present'] is False
assert local['state']=='PASS'
with (D/'fusion_gradient.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
terminal=next(r['norm'] for r in rows if r['parameter']=='output.weight')
report=f'''# 原EI无MSRA：均值基线与新聚合接口核验

日期：2026-11-18。状态：**工程预检通过，未训练，未进行分类性能评价。**

## 1. 已退出MSRA默认路径

本次直接构建原始EIFusion，严格加载仅在488条拟合记录上训练的原EI权重：

`reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/checkpoints/EI/runs_0/best_model.pkl`

检查点SHA256：`{p['checkpoint_SHA256']}`。

完整模型状态SHA256前后相同：`{p['model_state_before']}`。

源码和实际模型结构两方面确认没有挂接MSRA，也没有MSRA参数。未加载MSRA检查点；此前MSRA特征不用于本次运算。原INT、CFP/OCT分类头及全局模态路由保持原样。

原EI权重在本轮开始前根据来源固定，没有根据本轮分数选择检查点；未改用另一组后续单图/多图训练终点。

## 2. 实际数据与来源

只处理正式训练fit_unique：488条唯一记录，758张OCT；类别数124/15/115/234，顺序no_amd/dry_amd/pcv/wet_amd。完整ID、标签、路径排序、候选数与offset均已核验。

本轮逐张重新获取的是**无MSRA权重对应的特征**，没有给旧MSRA缓存改名。先逐批复现已有fit488配对缓存中的EI列，再在相同第一阶段排序首张OCT、同一CFP及INT上下文下处理第二阶段额外OCT。

均值接入沿用已有冻结原前向的postnorm CLS接口。原生分类头及路由实际重新计算，不手工拼接异源特征。已有单图融合分数、两路分数、两路CLS和路由在全部488条上均逐值复现。

当前均值结果是沿原接口生成的训练缓存；没有声称它与另一份不存在的独立均值权威缓存完成比较。

## 3. 原型及等价性

新原型仍为Linear(768,16)→GELU→Linear(16,4,bias=False)，实际12,368参数。在实例维度按类别归一化，将相对于均匀实例权重的中心化分类证据残差加入原OCT均值分数。

|检查|实际结果|
|---|---|
|加载MSRA|否；无相关模块和参数|
|已有488条原EI单图缓存|逐值复现，最大差0|
|原生均值与冻结读出表达式|逐值一致|
|新聚合零初始化的最终logits|最大差0|
|新聚合零初始化的最终概率|最大差0|
|初始化实例权重|严格均匀|
|单OCT记录|与原单图结果逐值一致|
|训练与推理读出前向值|逐值一致|
|本地独立缓存重算|488条融合分数逐值一致|

## 4. 真实融合梯度与冻结

仅用正式训练顺序每类前2条、共8条记录，计算一次最终融合交叉熵；不加入辅助损失，不更新参数。

末层output.weight梯度范数为**{terminal}**，有限、非零。hidden.weight与hidden.bias初始梯度为0，是末层零初始化的正常链式结果；不把它解释为梯度断开。

原EI全部参数梯度None，eval状态不变；完整模型参数与缓冲区、检查点文件、关键源码前后哈希一致。新原型参数也没有变化，梯度已清空。没有删除原EI的detach；独立读出只保留新残差的可微路径，并核验前向等价。

## 5. 执行范围与开销

GPU：{done['GPU']}。服务器执行约{done['seconds']:.2f}秒；冻结原模型前向{done['full_model_forward_calls']}次。峰值allocated为{done['peak_allocated_bytes']:,}字节，约{done['peak_allocated_bytes']/2**30:.2f} GiB，非GPU总显存。

原编码器CUDA BF16；新聚合和融合损失FP32。反向传播1次，优化器实例0、参数更新0。未运行开发集或Test，也未计算mAP、F1或正确数；本轮没有新的分类效果结论。

## 6. 交付及下一步

`verified_download/fit488_per_image_cache.npz`包含同源逐图CLS、逐图分数、均值CLS、CFP/OCT原分数、路由、均值融合分数及ID/标签/路径/offset。`readout_state.npz`是原头与路由的导出张量，不是训练后的新权重。各文件回传SHA256已核验。

本次步骤1、2完成：**原EI无MSRA基线已固定，新聚合初始化与真实梯度已通过。** 下一阶段可以据此固定均值、类别无关实例聚合、类别特异实例聚合的同源匹配对照；本轮没有自动启动该训练。

工程通过不代表按类别聚合已经有效，更不代表新模块已解决wet/PCV错误。后续必须同时披露纠错和新增错误，并判断类别特异版本是否超过普通实例加权。

488条缓存是训练内输入，不是OOF。开发集已反复使用，患者级独立性UNKNOWN；不能把未来同一开发集上的差值称为独立泛化证据。已有Test不得用于指导改权重。
'''
with (H/'原EI无MSRA基线与聚合接口核验报告.md').open('x',encoding='utf-8') as f:f.write(report)
with (H/'final_status.json').open('x',encoding='utf-8') as f:json.dump(dict(state='COMPLETE_STOPPED',MSRA=False,precheck='PASS',training_started=False,updates=0,dev=False,Test=False,next='fixed-budget matched pooling comparison, not launched'),f,ensure_ascii=False,indent=2)
files=[p for p in H.iterdir() if p.is_file() and p.suffix not in ['.log']]+[p for p in D.iterdir() if p.is_file()]
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for path in files:f.write(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path)+'\n')
print(json.dumps({'report':'written','training':False,'MSRA':False}))
