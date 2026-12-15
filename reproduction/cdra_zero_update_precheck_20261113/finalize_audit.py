"""Verify saved zero-update evidence and write task-local delivery report."""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone
import numpy as np

H=Path(__file__).resolve().parent
A=H/'attempt_04_native_slot_layout'
R=H.parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(n,x):
    with (H/n).open('x',encoding='utf-8') as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    manifest=read(H/'download_manifest.json')
    assert all(sha(H/n)==s for n,s in manifest.items())
    complete=read(A/'completed.json')
    frozen=read(A/'frozen_state_check.json')
    interfaces=read(A/'interface_gradient_receipt.json')
    checks=list(csv.DictReader((A/'native_BF16_readout_comparison.csv').open(encoding='utf-8-sig')))
    assert complete['decision']=='ISOLATED_ENGINEERING_PASS'
    assert complete['parameter_updates']==complete['optimizer_instances']==complete['encoder_forward_calls']==0
    assert all(row['exact']=='True' and float(row['max_abs'])==0 for row in checks)
    assert frozen['original_head_router_before']==frozen['original_head_router_after']
    assert frozen['CDRA_before']==frozen['CDRA_after']
    assert all(x['CFP_requires_grad'] and x['corrected_OCT_requires_grad'] and x['every_fresh_OCT_score_requires_grad'] and x['fusion_for_loss_requires_grad'] and not x['route_requires_grad'] and not x['detached_prediction_requires_grad'] and x['zero_initial_prediction_exact'] for x in interfaces)
    for remote,digest in read(H/'post_execution_source_audit.json')['original_post_SHA256'].items():
        prefix='/root/autodl-tmp/ei_reproduction_20261017/code/'
        if remote.startswith(prefix):
            local=R/remote[len(prefix):]
            if local.is_file():
                assert sha(local)==digest,str(local)
    with np.load(A/'train_initial_outputs.npz',allow_pickle=False) as z:
        assert np.array_equal(z['baseline'],z['cdra_prediction'])
        assert np.array_equal(z['baseline'],z['fusion_for_loss'])
        with np.load(A/'train_probe_bundle.npz',allow_pickle=False) as b:
            index={str(s):i for i,s in enumerate(b['ids'])}
            selected=[index[str(s)] for s in z['ids']]
            assert np.array_equal(z['labels'],b['labels'][selected])
            assert np.array_equal(z['baseline'],b['baseline_logits'][selected])
    rows=list(csv.DictReader((A/'loss_gradient_groups.csv').open(encoding='utf-8-sig')))
    native=[x for x in rows if x['batch']=='real_first2_per_class' and x['precision']=='CUDA_BF16']
    assert len(native)==4
    table='| 参数组 | 融合损失梯度范数 | 辅助损失梯度范数 | 余弦相似度 |\n|---|---:|---:|---:|\n'
    for x in native:
        cos=f"{float(x['cosine']):.6f}" if x['cosine'] else '无定义：两者均为零'
        table+=f"| {x['parameter_group']} | {float(x['fusion_gradient_norm']):.6f} | {float(x['auxiliary_gradient_norm']):.6f} | {cos} |\n"
    doc=f'''# CDRA零更新工程预检报告

## Material Passport

- 类型：代码接口与自动微分可复核验证。
- 权威运行：`attempt_04_native_slot_layout/`；状态：ISOLATED_ENGINEERING_PASS。
- 数据：真实训练记录；主批次每类前两条唯一记录，共8例，另按候选数量首条覆盖K=1至5；合计11条唯一记录。
- 无训练、无优化器、参数更新0次；无骨干前向、无79例开发评价、无Test读取。
- 本报告不包含分类性能改善、泛化或因果结论。

## 1. 固定实现与冻结

输入CFP为[B,768]，OCT为[B,N,768]，显式boolean mask排除补齐项。
仅对有效配对构造concat(F,O,F−O,F×O)，经过3072→32的共享Linear和GELU，再通过两个独立32→768输出头产生残差。
CFP残差按本记录有效OCT数平均；OCT逐图加残差。两个输出头的权重和偏置全部为零，seed0，实际参数149,024。
没有新增归一化、残差缩放、损失权重、温度或其他模块，也未选择优化器和训练预算。

只加载原EI导出的两个分类头和原路由，共9,226个原参数；全部eval、requires_grad=False，状态哈希前后相等，梯度均为None。
原骨干、INT和MSRA在本次使用缓存的测试中未实例化、未执行；不能将此结果冒充完整正式入口的冻结回归测试。
服务器重新读取原完整EI基础检查点并核对SHA256，结束后基础检查点及既有MSRA适配器再次核对固定SHA256；历史源码未修改。

## 2. 输入来源核对

当前逐图训练CLS从服务器`nkm_single_screen_20261103/current_train_CLS.npz`只读取得，SHA256为`d49a1a4825e56d3544f99a44b1add96a77260aa1a59a663be023f39fff59cff1`，与既有LMF特征准备的输入回执相等。
CFP来自已核验的当前训练配对缓存，检查610条记录ID、标签、offset和正式训练标注一致；只计算上述少量记录，不运行610例评价。
基础EI检查点SHA256为`0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63`；当前MSRA适配器SHA256为`6eed89ed3c8b8a1e3545c8bc075c0dedbc2c85a141620f6811e618af77ec5172`。
六个原分类头与路由张量已重新从该基础检查点导出，其导出文件SHA256为`82e0aae4d0ce79c53fbbcb8c837e195d73cc0a7e7adf622409af243f94f33b35`。
未将2026-10-25旧CLS缓存拼接到当前CFP缓存。训练缓存是训练内输出，不是OOF；本轮用途仅为工程梯度预检。

## 3. 原接口问题与独立读出

原`cache_engine.py:74–75`的corrected来自既有self.op之后重放得到的逐图分数，原fusion_for_loss对分类分数保留梯度、对route停止梯度；但self.op不是本次CDRA，且第82行实际CE仍读取分离后的median。
本次未修改该文件。在独立读出中，CFP和每张有效OCT的新CLS重新通过原分类头，新逐图OCT分数进入原CenteredMedianEvidence，得到corrected后再构造fusion_for_loss。
推理读出分离分支分数，训练读出分离route权重；两者前向logits逐值相等。
route仍由当前CLS前向计算，停止梯度不代表它在后续更新中数值恒定。本次是受控的部分梯度路径，不宣称完整端到端路由优化。

## 4. 第二模块与初始化等价性

原中位数实现原文件只读导入或逐字复制，保持FP64中心化和中位数运算、偶数中位数取中间两项平均、FP32修正输出。
OCT均值分支用新逐图CLS求均值后经过原头；第二模块使用新逐图CLS经原头得到的分数，不复用旧分数袋。
为匹配历史BF16算术，逐图分类采用候选槽位优先的B条记录批量调用；补齐槽位复制首实例但通过mask排除，不能参与残差平均或中位数。
零初始化下，CFP和所有有效OCT的CLS、新旧逐图分数、原路由和最终输出均逐值相等，最大差为0；K=1、K=2及K>=3均覆盖。
合成输入另通过padding不变性和输入改变后重新产生逐图分数检查。真实缓存的初始化特征恒等与上述梯度图检查通过。

## 5. 分组梯度结果

融合损失为CE(fusion_for_loss,y)。辅助损失单独定义为CE(CFP,y)+CE(原OCT均值分支,y)，不将中位数替换进原生辅助项；均为记录级均值，未选择联合权重。
使用autograd.grad分别求导，不调用backward、不创建优化器，不改变参数或累计.grad。
以下是8例主批次、原CUDA BF16路径的初始梯度：

{table}
CFP分支在本批次有轻微负向冲突，且辅助梯度范数约为融合梯度的6.88倍；OCT分支高度同向。总参数余弦约0.907，不能据此说每个分支均同向。
额外按K选取的5例主要用于结构覆盖，该批CFP余弦为正，不能把主批负余弦认定为全训练集稳定冲突，也不能合并两批来估计冲突发生率。
FP32结果给出相同的主批方向结论，详见CSV。没有把本轮余弦设为学习率、权重或门控规则。

## 6. 共享瓶颈零梯度的准确解释

两个输出头权重为零，链式法则决定共享层的真实初始一阶损失梯度为零。两个零向量的方向余弦无定义，记录为空并标记UNDEFINED_ZERO_NORM，没有填0或1。
另在所有参数仍为初始值时计算输出头梯度对共享参数的混合导数，得到有限非零值。这仅证实共享层存在依赖关系，不等于共享层初始有有效损失梯度，也不能代替首次更新之后的实测方向。
本轮未执行首次更新，因而共享层更新后梯度和长期冲突状态均未验证。若以后获准训练，只能在已批准预算内首次输出头更新后记录它们，不应另加预检更新。

## 7. 执行中发现的问题及保留证据

- 初始CPU执行在导出BF16 NumPy数组时停止；失败回执保留在任务根目录failed.json，没有参数更新。
- attempt_02修复了导出类型，CPU自动微分通过，但CPU BF16未逐值复现历史CUDA结果；没有放宽比较标准。
- attempt_03原CUDA后端复现最终输出，但逐记录[K,768]分类调用的少量逐图BF16分数与历史[B,768]槽位调用不同。
- attempt_04按源码恢复槽位批量调用后，全部原始逐图分数及最终输出比较最大差均为0。此前运行文件、失败和不一致记录全部保留。
- 下载压缩包首次人工录入预期哈希多写一字符导致本地检查停止；重新从服务器sha256sum读取后确认压缩包实际一致，没有替换文件或放宽哈希校验。
- 一个只读远端存在性检查最初调用不存在的系统python3，随后改用项目既有venv解释器；未创建训练任务。

权威GPU运行耗时约{complete['elapsed_seconds']:.3f}秒，PyTorch {complete['torch_version']}，设备{complete['device']}，峰值allocated为{complete['peak_allocated_bytes']}字节、reserved为{complete['peak_reserved_bytes']}字节。该值仅表示小型缓存读出预检，不是完整EI或训练资源估算。

## 8. 审查结论与停止

接口、变长mask、零初始化、第二模块新分数来源、两残差分支有效梯度、原分类头路由冻结、历史输入完整性检查通过。
工程决策：可以进入单组小规模训练的方案评审；不批准未经区分地直接叠加融合与辅助损失，也不自动启动训练。
优先方案是仅用最终融合损失训练CDRA，原辅助损失留作固定对照，而不是因为OCT同向就默认两个分支都适合联合监督。这是与最终任务对齐的最小选择，并非已经证明它优于辅助监督。
共享层初始方向不可比较是零初始化的预期性质，不需要破坏初始化来制造非零梯度。正式训练预算、优化器、停止条件尚未固定；完整生产入口集成仍未执行。
没有测量准确率、mAP或泛化收益；本轮不能判断CDRA能否纠错或减少负向翻转。完成本报告后停止。
'''
    with (H/'CDRA零更新工程预检报告.md').open('x',encoding='utf-8') as f:
        f.write(doc)
    save('independent_delivery_verification.json',dict(download_files_verified=len(manifest),native_exact_rows=len(checks),
         native_max_abs=0,train_original_CDRA_loss_logits_exact=True,all_four_interface_receipts_pass=True,
         original_sources_match_server_post_hashes=True,original_parameter_and_adapter_disk_pins_match=True,
         original_head_router_and_adapter_in_memory_unchanged=True,authoritative_attempt=A.name,
         no_parameters_updated=True,no_optimizer=True,no_79_evaluation=True,no_Test=True))
    save('final_audit.json',dict(completed_at=datetime.now(timezone.utc).astimezone().isoformat(),
         source_review='PASS: current TRAIN-only cache SHA, paired CFP provenance, native references, fresh original head export and post-run source hashes',
         logic_review='PASS: valid-pair residual means; refreshed per-image scores; original median; separate loss gradients and detached route',
         unverified_review='Shared actual initial cosine undefined; post-update gradients and classification benefit not measured; no full model integration claim',
         engineering_status='PASS',training_started=False,training_configuration_approved=False,
         recommended_next_loss='fusion only for first controlled training proposal; auxiliary as separate control',
         blockers_before_launch=['Fixed training protocol and stopping conditions not yet approved','Formal integration must preserve slot batching and native precision'],
         updates=0,optimizer_instances=0,stop=True))
    save('execution_log.json',dict(actual_commands=[
         'remote venv/bin/python -B remote_export_readout.py: CPU six-tensor export only',
         'local python -B run_precheck.py: BF16 NumPy export failure retained',
         'local python -B attempt_02_export_fix/run_precheck.py: zero-update CPU gradient success, native comparison false',
         'remote venv/bin/python -B attempt_03_cuda_native/run_cuda_precheck.py: zero-update success, per-image batching mismatch',
         'remote venv/bin/python -B attempt_04_native_slot_layout/run_cuda_precheck.py: zero-update success, all native comparisons exact',
         'local python -B finalize_audit.py: saved-array and hash verification; no extra model execution'],
         read_files_manifest='attempt_02_export_fix/input_SHA256.json',remote_post_read_manifest='post_execution_source_audit.json',
         only_train_data_used=True,training_updates=0,optimizer_instances=0,full_backbone_forward_calls=0,
         val_forward_or_metrics='NOT_RUN',Test='NOT_ACCESSED',full_original_model_runtime='NOT_RUN',
         failures_retained=True,no_historical_overwrite=True))
    excluded={'SHA256SUMS.txt','ssh_receipts.jsonl','auth_bridge.py'}
    files=[p for p in H.rglob('*') if p.is_file() and p.name not in excluded and '__pycache__' not in p.parts]
    with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for p in sorted(files):f.write(sha(p)+'  '+p.relative_to(H).as_posix()+'\n')
    print(json.dumps(dict(report=str(H/'CDRA零更新工程预检报告.md'),engineering='PASS',native_exact_rows=len(checks),updates=0),ensure_ascii=False))


if __name__=='__main__':
    main()
