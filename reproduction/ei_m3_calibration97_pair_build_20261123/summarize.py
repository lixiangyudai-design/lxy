"""Verify the final paired arrays, then write the calibration decision."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERVER = HERE/'server_results'
CLASSES = ('no_amd','dry_amd','pcv','wet_amd')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def load(path):
    with np.load(path,allow_pickle=False) as source:
        return {k:source[k] for k in source.files}


def probs(z):
    exponent = np.exp(z.astype(np.float64)-z.max(1,keepdims=True))
    return exponent/exponent.sum(1,keepdims=True)


def main():
    metrics = read(HERE/'coverage.json')
    fit = read(HERE/'candidate_fit_receipt.json')
    gpu = read(SERVER/'training_completed.json')
    complete = read(SERVER/'backbone_completed.json')
    assert gpu['step']==147 and gpu['unique_train_seen']==390
    assert gpu['frozen_before_SHA256']==gpu['frozen_after_SHA256']
    assert sha(SERVER/'msra_adapter_step0147.pt')==gpu['adapter_checkpoint_SHA256']
    assert all(sha(SERVER/name)==digest for name,digest in complete['exports'].items())
    assert all(sha(HERE/'candidate'/name)==digest for name,digest in fit['frozen_files_SHA256'].items())
    assert sha(HERE/'calibration_pairs.csv')==metrics['Pair_CSV_SHA256']
    with (HERE/'calibration_pairs.csv').open(encoding='utf-8-sig',newline='') as handle:
        table = list(csv.DictReader(handle))
    data = load(HERE/'calibration_pairs.npz')
    n = len(data['ids'])
    assert n==97 and [r['id'] for r in table]==data['ids'].tolist()
    assert Counter(r['true_class'] for r in table)==dict(zip(CLASSES,[25,3,22,47]))
    accepted_nothing = np.zeros((n,1),dtype=bool)
    native = data['median_logits']
    candidate = data['candidate_logits']
    assert np.array_equal(np.where(accepted_nothing,candidate,native),native)
    assert np.array_equal(np.where(accepted_nothing,candidate,data['anchor_logits']),data['anchor_logits'])
    for key in ('median','anchor','candidate'):
        z = data[key+'_logits']
        probability = probs(z)
        winner = z.argmax(1)
        assert np.array_equal(probability.argmax(1),winner)
        for i,row in enumerate(table):
            assert row[key]==CLASSES[winner[i]] and row['true_class']==CLASSES[data['labels'][i]]
            for c,j in zip(CLASSES,range(4)):
                assert float(row[key+'_'+c+'_logit'])==float(z[i,j])
                row[key+'_'+c+'_prob']=float(probability[i,j])
            row[key+'_top1_probability_margin']=float(np.diff(np.sort(probability[i])[-2:])[0])
    for i,row in enumerate(table):
        row['CFP_route_delta_candidate_minus_original']=float(data['candidate_route'][i,0])-float(row['original_CFP_route'])
        row['CFP_route_delta_candidate_minus_anchor']=float(data['candidate_route'][i,0])-float(data['anchor_route'][i,0])
        row['OH_candidate_logit_max_delta_vs_median']=float(np.abs(candidate[i]-native[i]).max())
    with (HERE/'逐记录配对概率与修正.csv').open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    around_anchor = metrics['anchor_to_candidate']
    around_median = metrics['median_to_candidate']
    ver = load(SERVER/'fit390.npz')
    fit_correct = int((ver['base'].argmax(1)==ver['labels']).sum())
    if fit['action_targets']==0:
        reason = f"390 条拟合记录中，原基线正确 {fit_correct}/390。既有拟合规则需要可通过改变 CFP、OCT 路由纠正的错误，而本次筛到 0 条。两个修正头都保持零初始化，候选分数逐值等于基线。这批数据没有产生选择器所需的有效修正样本。"
        assert fit['anchor']['accepted_updates']==fit['raw']['accepted_updates']==0
        assert np.array_equal(candidate,native)
    elif around_anchor['repaired']==0 or around_anchor['harmed']==0:
        reason = f"390 条拟合记录中，原基线正确 {fit_correct}/390，符合原拟合规则的修正目标有 {fit['action_targets']} 条。97 条校准记录的实际配对只有 {around_anchor['repaired']} 条正向和 {around_anchor['harmed']} 条负向修正，尚未同时观察到选择器需要区分的两类事件。"
    else:
        focus = [row for row in metrics['per_class'] if row['class_name'] in ('dry_amd','pcv')]
        reason = f"390 条拟合记录中，原基线正确 {fit_correct}/390，符合原拟合规则的修正目标有 {fit['action_targets']} 条。校准集中存在两种修正结果，dry AMD 和 PCV 的实际覆盖分别为 {[row['repaired'] for row in focus]} 条纠错。当前收据只支持进一步审阅配对来源，选择器保持未训练。"
    lines = [
        '# 模块三同源修正配对核验',
        '',
        '## 执行结果',
        '',
        '复用只使用 390 条记录训练的 CFP、OCT 和 EI 检查点。在同一 390 条记录上更新 MSRA 147 步，使用同一批冻结分数尝试拟合一组历史固定路由修正。候选的归一化和参数封存后，才在 97 条上计算配对结果。所有原 EI 参数与缓冲区的训练前后哈希相同。',
        '',
        '| 类别 | 校准条数 | 原基线正确 | 修正前参考正确 | 修正后正确 | 纠错 | 新增错误 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in [around_anchor]+metrics['per_class']:
        lines.append(f"| {r['class_name']} | {r['n']} | {r['median_correct']} | {r['baseline_correct']} | {r['candidate_correct']} | {r['repaired']} | {r['harmed']} |")
    lines += [
        '',
        f"第三模块候选相对无修正的原基线纠错 {around_median['repaired']} 条、新增错误 {around_median['harmed']} 条。表中末两列按历史固定路由参考计算。",
        '',
        '| 条件 | mAP | mAUC | Macro-F1 | Accuracy |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for k,title in [('median','EI＋MSRA＋多图稳健聚合'),('anchor','修正前参考'),('candidate','固定修正候选')]:
        m=metrics['metrics'][k]
        lines.append(f"| {title} | {m['mAP']:.4%} | {m['mAUC']:.4%} | {m['F1']:.4%} | {m['accuracy']:.4%} |")
    lines += [
        '',
        '## 判断',
        '',
        reason,
        '',
        '前两模块原预测的拒绝路径通过逐值检查。患者级独立性仍未知，97 条仅用于本次配对诊断。保留 122 条评价集，原正式 Test 和 119 条混合集均未读取。本轮未拟合选择器，也未重训 CFP、OCT 或 EI。',
        '',
        '原始 GPU 完成回执、候选固定拟合回执、配对 CSV、NPZ 和哈希清单均已保存。',
        '',
    ]
    with (HERE/'模块三同源修正配对核验.md').open('x',encoding='utf8') as handle:
        handle.write('\n'.join(lines))
    files = ['protocol.json','run_backbone.py','fit_candidate.py','summarize.py','candidate_fit_receipt.json',
             'coverage.json','per_class_coverage.csv','calibration_pairs.npz','calibration_pairs.csv',
             '逐记录配对概率与修正.csv','模块三同源修正配对核验.md','server_results/sha256.json']
    with (HERE/'SHA256SUMS.txt').open('x',encoding='utf8') as handle:
        handle.write(''.join(f'{sha(HERE/name)}  {name}\n' for name in files))


if __name__=='__main__':
    main()

