"""Local saved-receipt verification; no GPU or model/image inference."""
import datetime
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

P = Path(__file__).resolve().parent
PROJECT = P.parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    archive = P/'real_preflight_small_results.tar.gz'
    digest = read(P/'download_receipt_20261022.json')
    assert sha(archive) == digest['archive_sha256']
    out = P/'real_verified_20261022'
    out.mkdir(exist_ok=False)
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            target = (out/member.name).resolve()
            assert target.is_relative_to(out.resolve()) and member.isfile(), member.name
            target.parent.mkdir(exist_ok=True, parents=True)
            with tar.extractfile(member) as src, target.open('xb') as dst:
                dst.write(src.read())
    server = read(out/'server_completion_verification.json')
    assert server['state'] == 'verified' and server['pipeline_exit'] == 0 and server['preflight_Python_exited']
    assert server['source_and_used_images_SHA_independently_rechecked']
    for rel, h in server['files'].items():
        assert sha(out/rel) == h, rel
    passed = read(out/'real_preflight/passed.json')
    init = read(out/'real_preflight/initialization.json')
    assert not (out/'real_preflight/failed.json').exists()
    assert passed['state'] == 'passed' and passed['formal_training_started'] is False
    assert passed['Test_evaluated'] is False and passed['probe_steps'] == 32
    assert passed['frozen_parameters_and_buffers_unchanged'] and passed['source_inputs_unchanged']
    assert init['base_state_sha256'] == passed['base_state_sha256']
    assert init['constructor_and_load_preserve_CPU_CUDA_RNG']
    assert init['new_initial_sha256'] == read(P/'cpu_interface_checks.json')['initialization']['initial_state_sha256']
    assert init['new_parameters'] == 183232 and init['trainable_parameters'] == 183040
    gradients = passed['first_gradient_norms']
    assert len(gradients) == 39 and all(np.isfinite(x) and x > 0 for x in gradients.values())
    trace = [json.loads(line) for line in (out/'real_preflight/four_case_probe.jsonl').read_text().splitlines()]
    assert [row['step'] for row in trace] == list(range(1, 33))
    assert all(np.isfinite(row['CE']) and 0 <= row['fit_accuracy'] <= 1 and row['base_gradients_None'] for row in trace)
    assert trace[0]['CE'] == passed['first_CE'] and trace[-1]['CE'] == passed['last_CE']
    assert trace[-1]['fit_accuracy'] == passed['last_training_fit_accuracy']
    ref = read(PROJECT/'reproduction/fusion_gradient_preparation_20261021/baseline_msra_reference.json')
    original_npz = PROJECT/'reproduction/fusion_gradient_preparation_20261021/baseline_validation.npz'
    assert sha(original_npz) == ref['validation_npz_sha256']
    assert passed['accepted_checkpoint_sha256'] == ref['checkpoint_sha256']
    expected = np.load(original_npz, allow_pickle=False)
    replay = np.load(out/'real_preflight/accepted_baseline_replay.npz', allow_pickle=False)
    for key in ['ids', 'labels', 'scores']:
        assert np.array_equal(replay[key], expected[key]), key
    z, y = replay['scores'], replay['labels']
    branch_reconstruction = replay['routes'][:, :1]*replay['cfp_second']+replay['routes'][:, 1:]*replay['oct_second']
    # BF16 multiplication/accumulation may round before float conversion; exact
    # baseline replay is the required invariant. Record float32 reconstruction.
    reconstruction_error = float(np.abs(branch_reconstruction-z).max())
    cm = confusion_matrix(y, z.argmax(1), labels=[0, 1, 2, 3])
    tp = cm.diagonal(); r = tp/cm.sum(1)
    tn = cm.sum()-cm.sum(0)-cm.sum(1)+tp; s = tn/(cm.sum()-cm.sum(1))
    metrics = {'mAP': float(average_precision_score(np.eye(4)[y], z, average='macro')),
               'mAUC': float(roc_auc_score(np.eye(4)[y], z, average='macro')),
               'mS2': float((2*r*s/(r+s)).mean()), 'accuracy': float(tp.sum()/cm.sum()),
               'confusion_matrix': cm.tolist(), 'recall': r.tolist()}
    for key in ['mAP', 'mAUC', 'mS2']:
        assert abs(metrics[key]-ref['validation_metrics'][key]) < 1e-12
    assert passed['CLS_tap_equals_real_second_classifier_input']
    for layout in passed['token_layout'].values():
        assert layout['prefix_tokens'] == 5 and layout['patch_tokens'] == 1024 and layout['prompt_tokens'] == 1
        assert layout['before_block'] == 11 and layout['num_blocks'] == 12
    memory = passed['memory']; peak = memory['peak_reserved_bytes']/(1024**3)
    result = {'state': 'verified_real_preflight', 'verification_date_client': '2026-10-22',
              'preflight_finished_at': passed['time'], 'pipeline_exit': 0,
              'actual_Python_exited': True, 'all79_baseline_scores_IDs_labels_exact': True,
              'baseline_metrics_independently_recomputed': metrics,
              'raw_branch_float32_reconstruction_max_error': reconstruction_error,
              'new_parameters': init['new_parameters'], 'trainable_parameters': init['trainable_parameters'],
              'gradient_tensors': len(gradients), 'initial_gradient_norm_min': min(gradients.values()),
              'initial_gradient_norm_max': max(gradients.values()),
              'all39_initial_real_gradients_nonzero_finite': True,
              'base_checkpoint_file_and_in_memory_state_unchanged': True,
              'used_images_count': len(read(out/'real_preflight/used_image_manifest.json')),
              'first4case_CE': trace[0]['CE'], 'last4case_CE': trace[-1]['CE'],
              'last4case_fit_accuracy': trace[-1]['fit_accuracy'],
              'peak_allocated_GiB': memory['peak_allocated_bytes']/(1024**3),
              'peak_reserved_GiB': peak, 'total_device_GiB': memory['total_device_bytes']/(1024**3),
              'GPU_jobs_after': server['GPU_jobs_after'], 'preflight_weights_not_reused': True,
              'formal_training_started': False, 'candidate_validation_metrics_computed': False,
              'Test_evaluated': False, 'server_kept_on': True}
    (P/'real_preflight_local_verification_20261022.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    lines = ['# DeMo双模态真实预检结果', '', '## Material Passport', '',
             '- 日期：2026-10-22（北京时间）。', '- 状态：真实checkpoint预检通过，退出码0，实际Python进程已退出。',
             '- 当前主智能体串行完成；服务器保持开启。未启动正式训练，未评估Test。', '',
             '## 结论', '',
             '**DeMo双模态64维版本具备进入受控筛选的工程条件。是否能提高验证指标尚未测试。**',
             '本轮通过原输出复现、真实token/CLS接口、39个新张量梯度、冻结状态和batch8显存检查。32步四例拟合成功仅说明该小样本上的可学习性，不能代替验证收益或独立泛化。', '',
             '## 核验结果', '',
             '| 项目 | 结果 |', '|---|---|',
             '| 原基线 | 已选EI+MSRA seed0，checkpoint SHA7f5acc62… |',
             '| 79例原输出 | scores、IDs、labels全部逐值相同 |',
             f'| 基线验证复算 | mAP {metrics["mAP"]*100:.6f}%；mAUC {metrics["mAUC"]*100:.6f}%；mS2 {metrics["mS2"]*100:.6f}% |',
             '| 接口 | CLS[B,768]、patch[B,1024,768]；排除4个register及末尾INT；CLS与实际第二分类器输入逐值一致 |',
             '| 新增参数 | 总183,232；可训练183,040 |',
             '| 初始梯度 | 39个可训练张量全部非零且有限 |',
             f'| 4例固定32步 | 训练CE {trace[0]["CE"]:.8f} → {trace[-1]["CE"]:.10f}；最后一步训练拟合准确率{100*trace[-1]["fit_accuracy"]:.0f}% |',
             f'| batch8 | 前后向有限；峰值allocated {result["peak_allocated_GiB"]:.3f}GiB，reserved {peak:.3f}GiB |',
             '| batch8样本数 | 4个真实训练病例重复两次，不是8个独立病例 |',
             '| 冻结基线 | 所有参数／缓冲区hash不变、无梯度；原文件SHA不变 |',
             '| 输入 | 已用训练／验证图像SHA再次独立核对 |', '',
             '## 适配含义与限制', '',
             '- 该模块是新的特征分类头，使用HDM和ATMoE处理第二阶段特征；没有新增logit残差旁路。读取特征不改变原模型输出，但新分类头本身不具有原EI的初始预测。',
             '- 原版三模态7组改为双模态3组，新增768→64输入投影，分类任务保留BN＋Linear读出；应引用DeMo并披露这些改造，不能称完整原版复现或仅靠命名认定创新。',
             '- 第二阶段已受到INT交互，三组只能称模态条件／联合表示，严格独有／共享解耦仍待实验。BatchNorm训练batch1仍不支持。',
             '- 四例来自训练集，每类一例、确定图像、无增强；固定32步SGD lr0.01是预检设置，不是正式超参搜索，不冒充200步过拟合或验证改善。',
             '- 新头没有计算验证指标。本报告中的验证三指标只用于核验原EI+MSRA基线。预检训练状态已丢弃，不供正式阶段初始化。',
             '- 真实batch8测量包含冻结编码器前向和新头反向，仅支持当前冻结路线的显存判断，不代表解冻编码器时也只需该显存。', '',
             '## 下一步建议', '',
             '可以进入一次预先固定预算的探索性筛选，但应先明确训练接线和匹配对照：固定现有EI+MSRA特征基线，比较DeMo头与相同数据／预算、容量相近的普通融合头；按原始验证mAP选点，并要求mS2不低于当前89.264922%。',
             '该建议不等于已经启动正式训练。继续筛选仍需披露已选seed0和重复使用79例验证集的探索性限制，不把结果当独立Test或论文新颖性证明。', '',
             '## 保存位置', '',
             '- 本地：reproduction/demo_bimodal_interface_20261021/real_verified_20261022。',
             '- 服务器：/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_bimodal_interface_20261021。',
             '- real_preflight_local_verification_20261022.json：本机独立复核；real_preflight/passed.json：服务器预检回执；four_case_probe.jsonl：32步训练拟合日志；accepted_baseline_replay.npz：同一次基线复现的原始分支与融合输出。', '']
    (P/'DeMo双模态_真实预检结果_20261022.md').write_text('\n'.join(lines), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
