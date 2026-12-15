"""Independently recompute the frozen122 arrays and write the completed report."""
from pathlib import Path
import sys,json,hashlib,csv
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    raw=HERE/'verified_download'
    assert read(raw/'chain_completed.json')['state']=='COMPLETE_STOPPED'
    protocol=read(HERE/'protocol_locked.json');split=read(HERE/'split_locked.json')
    with np.load(raw/'heldout122_outputs.npz',allow_pickle=False) as f:z={k:f[k].copy() for k in f.files}
    assert z['ids'].tolist()==split['holdout_ids']
    assert not(set(split['fit_ids'])&set(z['ids'].tolist()))
    assert np.bincount(z['labels'],minlength=4).tolist()==[31,4,29,58]
    receipt=read(raw/'export_completed.json');assert sha(raw/'heldout122_outputs.npz')==receipt['output_SHA256']
    checks={};metrics={};changes=[]
    for condition in protocol['diagnostic_conditions']:
        actual=evaluate(z[condition],z['labels'])['metrics']['softmax'];historical=receipt['metrics'][condition]
        diff=max(abs(actual[k]-historical[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])
        assert diff==0,(condition,diff)
        assert actual['confusion_matrix']==historical['confusion_matrix']
        checks[condition]=dict(max_metric_difference=diff,correct=int((z[condition].argmax(1)==z['labels']).sum()),confusion_exact=True)
        metrics[condition]=actual
    y=z['labels'];names=protocol['diagnostic_conditions']
    for a,b in zip(names[:-1],names[1:]):
        pa=z[a].argmax(1);pb=z[b].argmax(1)
        changes.append(dict(source=a,target=b,corrected=int(((pa!=y)&(pb==y)).sum()),new_errors=int(((pa==y)&(pb!=y)).sum()),changed_prediction=int((pa!=pb).sum())))
    with (HERE/'阶段纠错与损害.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
    completed={stage:read(raw/'stages'/stage/'completed.json') for stage in ['CFP','OCT','EI','MSRA']}
    for s,r in completed.items():
        assert r['updates']==protocol['updates'][s]
        assert r['unique_seen']==488 and not r['excluded122_seen_by_training']
        assert r['frozen_parameters_and_buffers_unchanged']
        assert r['unique_train_ids_SHA256']==sha(HERE/'collections/fit_unique/anno.txt')
    elapsed=sum(r['seconds'] for r in completed.values())
    source=list(csv.DictReader((raw/'训练外分支可纠错空间.csv').open(encoding='utf-8-sig')))
    text='''# 单条训练外上游链路诊断报告

## Material Passport
状态：实际运行完成，冻结输出独立复算通过。只训练一条固定预算上游链路；未训练第三模块，未访问Test或79例开发集。

## 本轮回答的问题
原122条记录虽未训练旧第三模块，却训练过旧EI和MSRA。本次从同一外部DINO起点，只在488条上重建任务CFP、OCT、EI、MSRA，核查新上游对122条的分支互补性。122仍是历史反复使用的开发记录，本次不将其称为新独立评价或患者级泛化。

## 真实训练执行
|阶段|固定更新|实际秒数|峰值显存GiB|
|---|---:|---:|---:|
'''
    for s,r in completed.items():text+=f"|{s}|{r['updates']}|{r['seconds']:.3f}|{r['peak_allocated_bytes']/2**30:.3f}|\n"
    text+=f'\n阶段累计时间{elapsed/3600:.4f} GPU小时（含阶段初始化和保存；不等于纯GPU核计算时间），另计冻结导出。各阶段只取终点；未读取122选检查点。调度按936平衡行计算，warmup118、cosine5900步；并非旧1168行的逐步同轨训练。\n'
    text+='''
## 122条冻结输出
|条件|正确数|mAP %|mAUC %|Macro F1 %|mS2 %|dry召回 %|PCV召回 %|
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for n,m in metrics.items():
        text+=f"|{n}|{checks[n]['correct']}/122|{m['mAP']*100:.4f}|{m['mAUC']*100:.4f}|{m['F1']*100:.4f}|{m['mS2']*100:.4f}|{m['recall'][1]*100:.4f}|{m['recall'][2]*100:.4f}|\n"
    text+='\n逐类完整指标、混淆矩阵与逐记录概率见verified_download内CSV及原始NPZ；本机独立复算四种条件的所有总体指标和混淆矩阵，与服务器差值为0。mAP/mAUC只使用Softmax口径，分类指标Macro。\n'
    text+='\n## 阶段纠错和新增错误\n'
    for c in changes:text+=f"- {c['source']} → {c['target']}：纠正{c['corrected']}，新增错误{c['new_errors']}，改变类别{c['changed_prediction']}。\n"
    text+='''
## 新上游的分支可纠错空间
下表仅分析跨模态交互后的CFP/OCT分支，二者不是互相独立的单模态模型。可调全局权重是存在性上界，不是拟合出的新路由；不输出诊断最优权重，不据此修改模型。

|类别|记录数|仅CFP正确|仅OCT正确|两路均错|均值融合错误中权重可修正|权重不可修正|
|---|---:|---:|---:|---:|---:|---:|
'''
    for r in source:text+='|'+ '|'.join(str(r[k]) for k in ['class_name','n','CFP_only','OCT_only','both_wrong','fusion_errors_global_weight_possible','fusion_errors_global_weight_impossible'])+'|\n'
    dry=next(r for r in source if r['class_name']=='dry_amd')
    text+='''
## 能确认与不能确认
可以确认新链路的488/122参数训练排除、实际来源、固定更新预算及这些终点输出。不能将旧122成绩与本次差异全归因于过拟合：训练记录数量、固定终点与历史选点、平衡样本和学习率轨迹均有区别。

只有4条dry，任何一条变化就对应25个百分点召回；记录数不是患者数。没有患者映射，不能排除同患者双眼或重复检查跨集合。旧CLS相关第三模块未被加载，其坐标和来源不能无审计迁移到新上游；本次也没有训练新头，因此不声称第三模块已获独立验证。

## 工程异常与保护
初次基础Python缺cv2；切换历史venv后发现本地Windows路径序列化问题。两次均在模型构造或参数更新前停止，累计0更新；失败目录完整保留。本目录修正为PurePosixPath并预检实际训练解释器、路径及元数据后，才执行本条链路。没有安装依赖、删除历史文件或增加有效训练次数。数据盘的8GiB预留改为同架构检查点实测字节预算加10%和1GiB余量，单独保留capacity_gate.json；不涉及科学接受条件变更。

## 决策与停止
本轮完成后停止。先依据新122的分支覆盖判断是否存在值得研究的纠错信息；存在性上界不能证明推理时可识别可靠性。即便有互补，也需要独立于小头拟合的数据评价动作选择，不能把本批记录既作该头训练又作验证。若dry有效错误或可纠错案例缺失，应明确报告样本覆盖不足，不通过重复采样或重新挑分割制造证据。

下一阶段不自动启动第三模块、交叉验证、八组合消融或Test。此报告不将当前数据变成独立泛化证明，也不将训练外分数退化直接判为模块创新无效。
'''
    with (HERE/'训练外上游链路诊断报告.md').open('x',encoding='utf-8') as f:f.write(text)
    with (HERE/'独立复算核验.json').open('x',encoding='utf-8') as f:json.dump(dict(state='VERIFIED_SAVED_OUTPUTS_ONLY',checks=checks,changes=changes,stage_caps_verified=True,upstream_fit_ids_verified=True,new_model_forward=False,Test=False),f,indent=2)
    print(json.dumps(dict(state='VERIFIED_REPORT_COMPLETE',metrics=checks,changes=changes,GPU_reference_hours=elapsed/3600),ensure_ascii=False))

if __name__=='__main__':main()
