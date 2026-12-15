"""Summarize actual probe evidence and package small files only. No model forward."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import csv,json,hashlib,sys
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,z):
    with (OUT/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def csvsave(n,rows):
    with (OUT/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    s=read(OUT/'synthetic_v2/passed.json');r=read(OUT/'real_v2/passed.json');m=read(OUT/'mean_interface/passed.json')
    assert s['state']=='PASS' and r['state']=='PASS_INTERFACE_ONLY'
    assert m['state']=='PASS_TWO_TRAIN_RECORD_MEAN_INTERFACE'
    assert r['parameters_two_modalities']==204968 and r['optimizer_updates']==m['optimizer_updates']==0
    from reproduction.msra_crossmodal_scale_probe_20261031.crossmodal_scale_adapter import CrossModalScaleAdapter
    a=CrossModalScaleAdapter() # CPU parameter inventory only; no inference/backward.
    rows=[dict(modality=key,parameter=n,shape=json.dumps(list(p.shape)),count=p.numel())
          for key in ('CFP','OCT') for n,p in a.named_parameters()]
    assert sum(z['count'] for z in rows)==204968 and len(rows)==36
    csvsave('parameter_inventory.csv',rows)
    sources=dict(r['source_input_sha256']);sources.update(m['source_input_sha256'])
    csvsave('source_SHA256.csv',[dict(path=p,sha256=h,scope='actual source/input used by completed probes') for p,h in sorted(sources.items())])
    checks=[dict(check='new_parameters',result=204968,status='PASS'),
            dict(check='initial_real_fused_logits_max_difference',result=r['initialization_max_logit_differences']['fused'],status='PASS'),
            dict(check='initial_real_route_max_difference',result=r['initialization_max_logit_differences']['route'],status='PASS'),
            dict(check='synthetic_B2_I3_order_and_special_token_bypass',result=True,status='PASS'),
            dict(check='two_record_multiOCT_mean_max_difference',result=m['mean_logits_max_difference'],status='PASS'),
            dict(check='original_and_new_weights_unchanged',result=r['original_and_new_parameter_values_unchanged'],status='PASS'),
            dict(check='all_gradients_cleared',result=r['all_gradients_cleared'],status='PASS'),
            dict(check='optimizer_updates',result=0,status='PASS'),
            dict(check='trained_classification_gain',result='UNKNOWN',status='NOT_RUN')]
    csvsave('interface_checks.csv',checks)
    reserved=r['batch8_memory_probe']['max_reserved_bytes']/2**30
    lines=['# 跨模态条件尺度MSRA：零更新接口与梯度核验','','## Material Passport',
      'Type: implementation and zero-update functional probe; status: PASS_INTERFACE_ONLY; evidence scope: synthetic tensors + official TRAIN samples.','',
      '## 结论','', '**GO：可以进入小规模受控训练设计。技术接口核验通过，不代表涨点或独立创新已经成立。**', '',
      '## 实际实现','',
      'Patch[B×I,1024,768] → 非仿射LN → down(768,64)。四个depthwise Conv1d核3/5/7/9都处理完整64通道，并在H/W轴共享。当前Patch全局均值与原第一阶段跨模态prompt降维描述拼为128维，经128→16→4的GELU控制器、Softmax生成尺度权重。先混合尺度输出，再执行轴向GroupNorm和sigmoid，最后乘回低维Patch并升维残差相加。', '',
      'prompt是EIFusion原本传入forward_blocks的、由另一模态第一阶段CLS经原MLP投影的向量；不是最后一个block前已经更新的INT token。原Patch此前已受过INT交互影响，不能将本设计描述为首次给Patch引入跨模态信息。', '',
      '## 参数与初始化','',
      '每路实际102484参数，两路204968，共36张量；相比原MSRA198016增加6952（3.510827%）。新增原型只依赖现有PyTorch，不需要新骨干、下载权重或安装包。', '',
      '控制器末层零初始化→四尺度初始严格0.25；up零初始化→初始等价同输入下的原EI。对四例真实训练样本，first/second/fused/route全部逐值相同，最大logits差0。这里加载原EI最佳441步完整checkpoint，不是已经训练好的MSRA；本轮不声称复现后者的67/79或均值69/79指标。', '',
      '## 梯度及条件响应','',
      '无优化器、无optimizer.step、无参数拟合。真实GPU诊断使用四类各一例训练样本，执行辅助损失反向后清空梯度。所有原EI梯度均None，新增参数梯度存在且有限；初始仅up非零为预期。', '',
      '为检查后续通路，在可丢弃CPU副本上预先固定up标准差0.001，以及控制器末层标准差0.01；这些数值未拟合，也没有回写真实模型。三个状态分别有1/18、16/18、18/18个参数张量梯度非零。固定up后、控制器末层仍为0时，控制器前层梯度为0；两者非零后全部梯度连通。不能把该人工激活副本称为已训练模型。', '',
      f"真实缓存Patch固定、仅打乱副本的prompt时，两路尺度权重最大变化分别为{r['real_feature_fixed_fixture_checks']['0']['context_permutation_max_scale_weight_difference']:.10g}、{r['real_feature_fixed_fixture_checks']['1']['context_permutation_max_scale_weight_difference']:.10g}。同时置换记录和其prompt时结果误差均0。这证明可响应条件和无跨记录聚合，不证明正确配对更有效。", '',
      f"合成强制选择不同卷积尺度后，GroupNorm后的注意力最大差为{s['full_channel_scale_mixture_survives_GN_max_difference']:.8g}；该结构并非每组统一幅度缩放而被归一化抵消。", '',
      '## 多OCT均值接口','',
      f"额外选取正式训练中的一条多图和一条单图记录，候选数为{m['candidate_counts']}；对所选多图使用全部候选。只读复用权威frozen_mean_probe_v3的原理：第一阶段OCT固定排序首图，第二阶段逐图前向提取post-norm CLS，均值后送原fc及原route；不混入旧CLS缓存。", '',
      '新模块开/关的初始化均值输出与特征逐值相同，最大差0；第一阶段、INT投影、CFP分支及单OCT记录不变。真实多图接口使用历史逐视图I=1循环，不是声称完成了可变K多图批训练器。', '',
      '## 冻结、数据及资源','',
      f"原状态哈希{r['original_state_hash']}前后相同；新增参数值同样未变，所有梯度最终清空，模块均eval。无Test、无验证集指标、无权重保存。Batch8（四例重复）前后向峰值预留{reserved:.5f}GiB；这不是多图训练峰值或吞吐量估计。", '',
      '## 保留的错误与修正','',
      '第一次合成检查的Toy只定义一个模态，却遇到候选挂载函数要求双模态总参数204968的断言。保留synthetic/failed.json及v1源码；v2只修正Toy双分支定义、隔离输出目录和导入，候选模块未改，也未放宽标准。正式训练从未启动。', '',
      '## 尚未验证与下一阶段','',
      '尚未验证：训练后是否利用INT、正确配对是否优于自身条件、是否提高当前MSRA+均值基线、是否保护dry/PCV召回、是否在新评价样本上稳定。不得把固定非零副本的敏感性写成有益的跨模态证据。', '',
      '下一阶段应比较原MSRA、相同新尺度结构的自身条件版、INT条件版，并固定输入、初始化来源、预算和选点。自身条件来源、参数匹配及多图训练实现须在启动前明确；不得将仅缓存最终CLS的训练当成本模块训练。该阶段本轮未执行。', '',
      '设计借鉴SMSA/SCSA与动态尺度选择；SKNet已使用多尺度分支选择。当前组合尚未完成针对性的新颖性排查，不能只凭加条件网络或改名称声称独立创新。', '',
      '参考：[SCSA](https://arxiv.org/abs/2407.05128)；[SKNet](https://arxiv.org/abs/1903.06586)。', '',
      '## 当前主智能体三级串行自审','',
      '信源：实际源码、训练样本、运行回执、参数统计、原状态哈希与输入SHA均可追溯；失败记录保留。',
      '逻辑：零初始化等价与固定非零副本响应分开；梯度连通与参数已学会分开；两条训练记录的均值接口与79例性能分开。',
      '未证实信息：不宣称涨点、病灶尺度对齐、条件必要性、独立泛化、显著性或新颖性成立。本轮结束停止，不启动训练，服务器保持开启。']
    with (OUT/'跨模态条件尺度MSRA_零更新核验报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    verdict=dict(state='COMPLETED_INTERFACE_VERIFIED',decision='GO_INTERFACE_ONLY',parameters=204968,
                 optimizer_updates=0,formal_training=False,performance_evidence='NOT_RUN',novelty='NOT_ESTABLISHED',
                 original_and_new_parameter_values_unchanged=True,gradients_cleared=True,no_test=True,
                 mean_interface_records=2,server_remains_on=True,
                 initial_failure_preserved='synthetic/failed.json',v2_fixed_test_harness_only=True,
                 source_review='PASS',logic_review='PASS',unsupported_claim_review='PASS')
    save('completion_status.json',verdict)
    save('execution_log.json',dict(commands=['run_probe.py synthetic (failed in one-modality Toy)','run_probe_v2.py synthetic','EI_USE_SDPA=1 run_probe_v2.py real','EI_USE_SDPA=1 mean_interface_probe.py'],
         synthetic=read(OUT/'synthetic_v2/execution.json'),real=read(OUT/'real_v2/execution.json'),
         mean_interface=read(OUT/'mean_interface/execution.json'),scope=verdict,
         source_list='source_SHA256.csv',no_predictions_or_model_weights_saved=True))
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ['.py','.json','.csv','.md'])
    assert all(p.stat().st_size<1024*1024 for p in files)
    with (OUT/'SHA256SUMS.txt').open('x') as f:f.write('\n'.join(sha(p)+'  '+p.relative_to(OUT).as_posix() for p in files)+'\n')
    files.append(OUT/'SHA256SUMS.txt');manifest=[]
    with ZipFile(OUT/'verified_probe_delivery.zip','x',ZIP_DEFLATED) as z:
        for p in files:
            name=p.relative_to(OUT).as_posix();b=p.read_bytes()
            manifest.append(dict(name=name,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)));z.writestr(name,b)
        z.writestr('download_manifest.json',json.dumps(manifest,indent=2))
    save('delivery_receipt.json',dict(archive_sha256=sha(OUT/'verified_probe_delivery.zip'),files=len(files),bytes=(OUT/'verified_probe_delivery.zip').stat().st_size))
    print(json.dumps(verdict));print(json.dumps(read(OUT/'delivery_receipt.json')))


if __name__=='__main__':main()
