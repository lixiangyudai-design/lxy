"""Fail-closed, static INT interface gate; Haar/attention/IDWT probe NOT_RUN.

The real EI INT receives only CLS, not spatial patch tokens. Under the task's
stage-2 stopping rule this file deliberately defines no wavelet or attention
module and executes no synthetic tensor computation or model forward.
It generates provenance and NOT_RUN receipts only. It does not import torch.
"""
from pathlib import Path
import ast
import datetime
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import zipfile
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REPRO = ROOT / 'reproduction'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    started=time.perf_counter(); started_at=datetime.datetime.now().astimezone().isoformat()
    outputs=['TEWF_ZERO_TRAIN_INTERFACE_AUDIT.md','tewf_interface_probe.json','source_manifest.json','execution_log.json']
    if any((OUT/n).exists() for n in outputs):
        raise SystemExit('STOP: prior audit output exists; use a new audit directory, do not overwrite')
    paths=[
      'nets/ei_fusion.py','nets/base_net.py','nets/processor.py','data/dataset.py',
      'reproduction/smsa_patch_adapter.py',
      'reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py',
      'reproduction/ei_oct_multi_instance_zero_train_20261025/protocol.json',
      'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/source_checks.json',
      'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/interface_checks.json',
      'reproduction/ei_oct_abmil_single_screen_20261025/actual_runtime_config_snapshot.json',
      'reproduction/ei_oct_deep_evidence_audit_20261025/head_export_receipt.json',
      'reproduction/ei_oct_deep_evidence_audit_20261025/readout_state.npz',
      'reproduction/ei_stage1_oct_context_sensitivity_20261025/source_dataflow_audit.md',
      'reproduction/ei_stage1_oct_context_sensitivity_20261025/_run/probe.py',
      'reproduction/ei_stage1_oct_context_sensitivity_20261025/_run/A_B_outputs.npz',
    ]
    before={n:sha(ROOT/n) for n in paths}
    def readj(n): return json.loads((ROOT/n).read_text(encoding='utf-8-sig'))
    cfg=readj(paths[9]);ref=readj(paths[10]);src=readj(paths[7])
    assert cfg['training_params']['img_size']==448 and cfg['training_params']['net']=='dinov2_b_ei'
    assert ref['checkpoint_SHA256_before']==ref['checkpoint_SHA256_after']==src['checkpoint_SHA256']
    assert before[paths[11]]==ref['readout_SHA256']
    for n,h in src['source_SHA256'].items():
        if n in before: assert h==before[n],n
    text=(ROOT/paths[0]).read_text(encoding='utf-8-sig')
    tree=ast.parse(text)
    ei_class=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='EIFusion')
    forward=next(n for n in ei_class.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    slices=[ast.unparse(n.value) for n in ast.walk(forward) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='first_feature_cls' for t in n.targets)]
    assert 'first_feature[:, :1]' in slices
    assert "MLP(proj_dim, proj_dim, [384])" in text and "self.projs_cls['{}_{}'.format(modality, _m)](first_feature_cls)" in text
    assert 'prompt_feature = torch.cat(prompt_feature, dim=1)' in text
    # Read ONLY .npy headers for already captured non-Test feature tensors.
    # No IDs, labels, scores, predictions or tensor payload values are loaded.
    headers={}
    cache=ROOT/paths[14]
    with zipfile.ZipFile(cache) as z:
        for name in ['A_first_cls_0','A_first_cls_1','A_INT_0_1','A_INT_1_0']:
            with z.open(name+'.npy') as f:
                version=np.lib.format.read_magic(f)
                if version==(1,0): shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
                elif version==(2,0): shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
                else: raise RuntimeError('Unsupported NPY metadata version')
                headers[name]=dict(shape=list(shape),dtype=str(dtype),fortran_order=bool(fortran),only_header_read=True)
    capture_source=(ROOT/paths[13]).read_text(encoding='utf-8-sig')
    assert "ctx['first'][k]=result[1][:,0].detach().clone()" in capture_source
    assert "v[:,0].clone() for k,v in ctx['prompts'].items()" in capture_source
    # Historical capture removes the CLS/prompt singleton dimension for both.
    assert headers['A_first_cls_0']['shape']==[79,768] and headers['A_first_cls_1']['shape']==[79,768]
    assert headers['A_INT_0_1']['shape']==[79,768] and headers['A_INT_1_0']['shape']==[79,768]
    try:torch_version=importlib.metadata.version('torch')
    except importlib.metadata.PackageNotFoundError:torch_version='NOT_INSTALLED'
    status={
      'overall_decision':'NO_GO', 'stop_stage':2,
      'stop_reason':'INT contains one global CLS token per source; zero spatial patch tokens; no traceable spatial grid at this interface',
      'stage1_static_source_gate':'PASS',
      'original_model_readonly_runtime_probe':'NOT_RUN',
      'runtime_probe_reason':'Static source suffices to reject spatial premise. Full checkpoint is a traced remote reference, not locally rehashed; no original model reconstruction or server access.',
      'stage2_spatial_grid_gate':'FAIL',
      'stage3_independent_wavelet_module':'NOT_RUN',
      'DWT':'NOT_RUN','high_frequency_bidirectional_attention':'NOT_RUN','IDWT':'NOT_RUN','interface_restoration':'NOT_RUN','reconstruction_error':None,
      'not_run_is_not_a_failed_numerical_test':True,
      'INT':dict(class_name='EIFusion',projection_class='MLP',container='projs_cls',source='nets/ei_fusion.py',definition_lines=[6,29,52,56],selection_line=74,call_line=88,
        input_shape=['B',1,768],input_level='stage1 post-norm global CLS only',spatial_patch_tokens=0,CLS_included=True,CLS_spatial_location=False,
        directional_outputs=[dict(name='0_1',meaning='OCT to CFP',shape=['B',1,768]),dict(name='1_0',meaning='CFP to OCT',shape=['B',1,768])],
        output_count=2,return_contract='two ModuleDict calls, not a single two-input/two-output INT class',
        per_target_prompt_shape=['B',1,768],expanded_prompt_shape=['B','I',1,768],grid=None,
        live_input_dtype='NOT_MEASURED_THIS_AUDIT',live_output_dtype='NOT_MEASURED_THIS_AUDIT',live_device='NOT_MEASURED_THIS_AUDIT',
        historical_runtime_policy='CUDA autocast bfloat16; original input/output dtype not preserved in float32 CPU exports; no new runtime claim'),
      'historical_feature_array_headers':headers,
      'historical_storage_note':'79 denotes concatenated records, not original batch size; source first_hook uses result[1][:,0], prompt capture uses v[:,0]; both are stored as [79,768]; float32 describes exported arrays only',
      'parameters':dict(module_instantiated=False,total=None,trainable=None,non_trainable=None,actual_added_to_EI=0,attention_heads=None,submodules=[],reason='NOT_RUN; no actual synthetic wavelet module to count'),
      'environment':dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,torch_installed_version=torch_version,torch_imported=False,device_used='CPU metadata and hashing only',imports=['pathlib','ast','datetime','hashlib','importlib.metadata','json','platform','sys','time','zipfile','numpy'],new_dependencies_installed=[],wavelet_library_imported=False),
      'pretraining':dict(new_weights_downloaded=False,new_backbone_required_by_executed_work=False,actual_pretraining_demand=0,full_TEWF_requirement='UNKNOWN; no verified author implementation/weight manifest'),
      'resource_usage':dict(GPU_memory_bytes=None,wavelet_runtime_seconds=None,model_forwards=0,backward_calls=0,optimizer_created=False,synthetic_tensors_created=0),
      'official_method':dict(title='Frequency-Aligned Cross-Modal Learning with Top-K Wavelet Fusion and Dynamic Expert Routing for Enhanced Retinal Disease Diagnosis',year=2026,
        paper='https://ojs.aaai.org/index.php/AAAI/article/view/37635',pdf='https://ojs.aaai.org/index.php/AAAI/article/download/37635/41597',method_equations=[3,4,5,6,7,8,9,10],official_source_code='NOT_VERIFIED',official_weights='NOT_VERIFIED',bounded_search='exact title and TEWF CMER code queries; no repository link in searched PDF text; not proof no public code exists',
        note='Full TEWF consumes spatial expert maps and CMER weights. Haar/high-frequency operations alone need no experts mathematically, but would not reproduce full TEWF.'),
      'scope':dict(Test_access=False,labels_read=False,prediction_payloads_read=False,classification_metrics_calculated=False,raw_images_read=False,original_model_modified=False,original_model_forward=False,synthetic_wavelet_executed=False,source_hashes_verified=True),
    }
    after={n:sha(ROOT/n) for n in paths};assert before==after
    manifest=dict(created_at=started_at,files=[dict(path=str(ROOT/n),role='read-only source/config/receipt or existing non-Test feature-header container',SHA256_before=before[n],SHA256_after=after[n],unchanged=before[n]==after[n]) for n in paths],
      original_full_checkpoint=dict(path=ref['checkpoint'],location='remote server; not accessed',historical_SHA256_before=ref['checkpoint_SHA256_before'],historical_SHA256_after=ref['checkpoint_SHA256_after'],current_SHA256_before=None,current_SHA256_after=None,current_rehash_status='NOT_AVAILABLE_LOCAL_NOT_ATTEMPTED',new_model_runtime_permitted=False),
      probe_script=dict(path=str(Path(__file__).resolve()),SHA256=sha(Path(__file__).resolve())),all_local_inputs_unchanged=True,remote_checkpoint_current_immutability='NOT_REVERIFIED; no remote access or write made')
    status['local_input_immutability']='PASS';status['remote_checkpoint_current_rehash']='NOT_RUN'
    log=dict(started_at=started_at,finished_at=datetime.datetime.now().astimezone().isoformat(),command=[sys.executable,*sys.argv],process_expected_exit=0,logical_result='NO_GO_STAGE2',audit_script_executed=True,
      stages=[dict(stage='static_interface',status='PASS'),dict(stage='historical_feature_headers_only',status='PASS'),dict(stage='spatial_input_gate',status='FAIL'),dict(stage='original_model_runtime',status='NOT_RUN'),dict(stage='synthetic_DWT_attention_IDWT',status='NOT_RUN'),dict(stage='local_source_config_receipt_hash_recheck',status='PASS')],
      actual_reads=paths,metadata_only_npz_keys=list(headers),errors=[dict(stage='audit_script_initial_static_parser',error='StopIteration: AST selector inspected only direct statements although CLS assignment is inside loop',resolution='Selected actual EIFusion class and forward method, then walked nested assignments; no scientific condition changed and no model was run'),dict(stage='historical_header_assertion',error='Initial audit assumed stored first CLS retained singleton dimension; actual array header is [79,768]',resolution='Read existing capture source: first_hook uses result[1][:,0] and prompt capture uses v[:,0]. Corrected storage assertion to exact real shape; live INT shape remains [B,1,768]. No tolerance or spatial gate relaxed.')],stop_reason=status['stop_reason'],wall_seconds=time.perf_counter()-started,no_classification_metrics=True,no_training=True,no_server_connection=True,
      literature_queries=['TEWF Top-K wavelet fusion','Top-K Expert-Guided Wavelet Fusion','Frequency-Aligned Cross-Modal Learning github','TEWF CMER github code'],literature_primary_sources=[status['official_method']['paper'],status['official_method']['pdf']])
    def link(n,title,line=None):return f'[{title}]({(ROOT/n).as_posix()}{":"+str(line) if line else ""})'
    metas='\n'.join(f"|{k}|{a['shape']}|{a['dtype']}|只读npy表头，未读数组值|" for k,a in headers.items())
    report=f'''# TEWF零训练INT接口核验

审计时间：{started_at}。结论：**NO-GO，阶段二不通过；不进入小波测试或训练。**

## 1. 核验等级，不能混为通过

|项目|状态|含义|
|---|---|---|
|源码静态接口|PASS|已核实CLS选择、两个投影调用、提示插入及下游|
|原模型只读推理形状核验|NOT_RUN|静态已足以发现阻断；完整检查点仅有可追溯远程引用，本轮未重新哈希或加载|
|空间令牌→网格|FAIL|INT每路只有一个全局CLS，没有空间patch；去掉CLS后空间令牌为0|
|独立Haar/双向注意力/IDWT|NOT_RUN|遵守阶段二失败即停止；未制造合成测试通过记录|
|训练实验候选|NO-GO|接口前提不成立，也未有该候选的分类证据|

本轮只是静态核查和旧特征表头核对，没有训练、反向、优化器、原模型前向、合成张量运算或分类指标计算。未访问Test、原图、标签或预测数组内容。使用academic-research-suite的核验原则，由当前主智能体串行执行。

## 2. 实际INT接口

核心源码：{link('nets/ei_fusion.py','EIFusion与MLP',52)}，MLP定义6–29，投影构造52–56，第一阶段64–76，跨模态调用81–90。

1. 两模态图像分别经过第一阶段`BaseNetWithFC.forward`。{link('nets/base_net.py','BaseNetWithFC',53)}53–62将DINO输出按CLS、register、patch拼成序列；21–49在实例I上聚合。当前第一阶段I=1。
2. **ei_fusion.py74明确`first_feature_cls = first_feature[:, :1]`**，只截取首个CLS；其余register和patch不进入INT投影。
3. 每路`MLP(768,768,[384])`即LN768→Linear768到384→GELU→Linear384到768。输入与输出均`[B,1,768]`，N=1且该令牌是全局CLS。没有二维坐标或H×W。
4. `projs_cls['0_1']`由OCT第一阶段CLS生成发给CFP的提示，`projs_cls['1_0']`由CFP CLS生成发给OCT的提示。它们是两个独立ModuleDict调用，不是一个同时接收两张空间图的双向attention类。共两个方向、每方向一个输出；目标模态只接收对侧的一个令牌。
5. 第90行在源模态维拼接；双模态时每个目标仍只有一个prompt。第100行扩展成`[B,I,1,768]`供每张第二阶段图使用。

### 真实dtype/device的可确认范围

本轮未新运行checkpoint，因此当前运行时dtype/device记NOT_MEASURED，不凭shape猜dtype。已存第一阶段敏感性脚本`_run/probe.py:48,82,94`显示历史模型在CUDA、BF16 autocast中运行，但导出函数统一`.float().cpu().numpy()`；该文件不能证明被导出前每个张量均为BF16。

只读取历史A缓存以下四个npy表头，没有读取数值、标签或分类输出：

|字段|保存形状|保存dtype|读取范围|
|---|---|---|---|
{metas}

79是拼接记录数，不是实际前向batch。first_hook用`result[1][:,0]`、INT保存用`v[:,0]`，两者都去掉了单令牌维，故保存`[79,768]`与原INT`[B,1,768]`相符，不能误认为768个空间token。导出float32/CPU不等于原推理float32/CPU。审计脚本最初对保存CLS维度的假设已据真实导出源码更正，错误和修正保留于execution_log；没有放宽原INT或空间条件。

## 3. 下游路径及多OCT边界

|环节|源码证据|实际行为|
|---|---|---|
|首阶段选图|{link('data/dataset.py','dataset.py',190)}190–201|历史train随机1张；eval排序首张；当前mean第一阶段仍首张OCT|
|INT输出插入|ei_fusion.py98–102、154–161|第二阶段图自身token与对侧prompt在token维拼接，再进入blocks；原154函数的注释写prepend，但实际cat是图token后附加prompt|
|当前MSRA替换forward_blocks|{link('reproduction/smsa_patch_adapter.py','MSRA实际forward_blocks',68)}68–89|前缀CLS+register，patch单独做SMSA，原prompt在尾部保留；在最后block前处理patch|
|第二阶段CLS与头|ei_fusion.py105–112|norm→实例均值→CLS→原Linear768到4；不是把原INT输出当作整张图|
|当前多图均值入口|{link('reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py','权威mean入口',133)}133–168|固定第一阶段OCT首图，逐候选得到第二阶段post-norm CLS后取均值，原CFP/INT/头/route保持|
|最终路由|ei_fusion.py116–130|两个第二阶段CLS拼接到1536，route1536到2，对两路logits加权|

MSRA源码确实有1024个patch断言；它们是另一个接口的空间token，不能挪来冒充INT的输入。即便另一处可从真实patch_embed确认空间网格，也不能把已压缩的CLS逆解回这些patch。完整patch网格来源/跨模态空间对齐本轮不扩大核查，记NOT_ASSESSED，因为候选指定的INT路径已无空间token。

## 4. 阶段二的具体阻断

- INT的N=1是CLS，不是单个空间patch；单独保留CLS后，空间token数是0，无法满足正整数H×W。
- 把768个通道改排成二维格子会混淆通道与空间；把CLS扩展成32×32需要复制、插值、生成或其他新映射，都不是可逆的空间恢复。
- 把CLS当`[B,768,1,1]`没有可供正常2D Haar划分的邻域；补零/边界延拓既不在本轮批准范围，也无法补回已丢失的空间结构。
- 从第一阶段提取patch再小波、跨模态交互、最后池化回一个prompt，虽然可能作为另一个新设计研究，但扩大了输入来源并增加新的空间聚合。返回形状相同不代表保留原INT语义；不能为本轮通过而强行压成单向量。
- CFP/OCT对应H×W是否语义对齐本轮未判断；同为768维只说明通道数一致，不证明空间或临床解剖对齐。

故不是“小波库装不上”或“训练后才知道”的问题，而是当前指定特征层级没有小波所需的空间表示。无需新前向或安装依赖即可停止。

## 5. TEWF原文与本轮思想验证边界

[AAAI2026官方论文页面](https://ojs.aaai.org/index.php/AAAI/article/view/37635)，[原文方法](https://ojs.aaai.org/index.php/AAAI/article/download/37635/41597)，DOI10.1609/aaai.v40i9.37635。原文式3–4对选出的专家空间特征分解；式5–7进行高频交互与二维重排；式8逆变换；式9–10含gate/spatial attention及CMER权重聚合。

这些是论文已实现的空间特征方法，不是EI的单CLS提示。Haar-DWT/IDWT算子本身无需专家、路由或预训练；但删掉CMER/top-K专家而只做wavelet不能声称完整TEWF移植。当前有限检索与官方PDF文本未定位到可核验作者仓库链接或权重清单，标NOT_VERIFIED；不等于断言不存在公开代码。未下载权重、仓库或数据集。

## 6. 实际参数、依赖及成本

没有实例化TEWF、attention或Haar测试模块，所以候选总/可训练/不可训练参数均为**NOT_RUN/UNKNOWN（JSON null）**，不能写成测得0参数。本轮实际加到原EI的参数为0，改动原模块0个，新权重0份。

审计脚本实际仅导入标准库及现有NumPy {np.__version__}（读取npy表头）；PyTorch安装版本通过包元数据读取为`{torch_version}`，**没有import torch**，没有安装或导入小波库。模型前向0、反向0、优化器0、合成张量0；候选GPU显存、DWT重建误差和运行时间均UNKNOWN/NOT_RUN。审计脚本自身耗时见execution_log，不冒充模型成本。

原骨干、INT、MSRA、分类头和训练流程均未修改。若以后研究patch级小波，应单独提出新输入/输出语义及聚合设计，不属于本轮已经通过的接口。当前不建议进入训练。

## 7. 完整性与停止

source_manifest逐项记录本轮读取的原源码、配置、小型权重导出件、缓存容器和历史回执的执行前后SHA；本地各项相等。完整checkpoint只有历史服务器路径及相同前后SHA回执，本轮未接触服务器，当前checkpoint哈希重核为NOT_AVAILABLE，不把历史回执当作本轮重新验证。由于从未构建或运行原模型，不存在需要靠新前向确认的原输出保持声明。

阶段二已FAIL，Haar/attention/IDWT与输出恢复均NOT_RUN；`tewf_interface_probe.py`是可复核的失败即停止审计脚本，没有伪造合成通过记录。原模型运行核验NOT_RUN与静态接口PASS分别列明。

最终五问：①INT为两方向各单CLS `[B,1,768]`投影；②在本轮原输入语义约束下不能进行空间小波交互；③独立小波测试未执行，不是通过；④实际新增参数/权重/依赖安装均0，候选参数和资源未测；⑤不满足后续开发条件，阻断点是INT空间表示缺失。完成后停止，不自动改patch路径或启动训练。
'''
    for n,obj in [('tewf_interface_probe.json',status),('source_manifest.json',manifest),('execution_log.json',log)]:
        with (OUT/n).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
    with (OUT/outputs[0]).open('x',encoding='utf-8') as f:f.write(report)
    print(json.dumps(dict(decision='NO_GO',stage2='FAIL',synthetic_probe='NOT_RUN',local_hashes_unchanged=True,output=str(OUT)),ensure_ascii=False))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
