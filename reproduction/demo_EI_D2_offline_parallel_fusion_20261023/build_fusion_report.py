"""Report fixed offline fusion results without adding weights or evaluating models."""
from pathlib import Path
from datetime import datetime
import json,csv,hashlib
import numpy as np
P=Path(__file__).resolve().parent
def load(n):return json.loads((P/n).read_text(encoding='utf8'))
def rows(n):
    with (P/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,s):
    with (P/n).open('x',encoding='utf8') as f:f.write(s)
def save(n,d):write(n,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(headers,data):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in data)+'\n'
protocol=load('fixed_protocol.json');results=load('全部融合结果.json');decision=load('筛选结论.json');preflight=load('prediction_preflight.json');endpoints=load('端点复现及对齐核验.json')
metricrows=rows('六个固定权重完整指标.csv');samples=rows('逐样本各权重概率与变化_474行.csv');wide=rows('79例逐样本预测与纠错.csv')
classes=['no_amd','dry_amd','pcv','wet_amd'];names=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
fulltable=table(['λ','mAP','mAUC','mS2','Macro P','Macro R','Macro F1','Accuracy','正确数'],
    [[f'{float(r["lambda"]):.2f}']+[f'{float(r[k+"_percent"]):.4f}' for k in names]+[r['correct']+'/79'] for r in metricrows])
guardtable=table(['λ','EI纠错','新增错误','no_amd召回','dry召回','PCV召回','wet召回','dry→wet','PCV→wet','筛选'],
    [[f'{float(r["lambda"]):.2f}',r['EI_errors_corrected'],r['new_errors_vs_EI']]+[f'{float(r[c+"_recall_percent"]):.4f}' for c in classes]+[r['dry_to_wet'],r['PCV_to_wet'],
    '保留（仅排序改善）' if r['eligible_intermediate_candidate']=='True' else ('端点参照' if float(r['lambda']) in [0,1] else r['failed_protections'])] for r in metricrows])
samplegroups=[]
for r in metricrows:
    w=float(r['lambda']);subset=[x for x in samples if float(x['lambda_value'])==w]
    for cl in classes:
        current=[x for x in subset if x['true_class']==cl]
        samplegroups.append(dict(lambda_value=w,true_class=cl,
            EI_errors_corrected=sum(x['corrects_EI_error']=='True' for x in current),
            new_errors_vs_EI=sum(x['new_error_vs_EI']=='True' for x in current)))
with (P/'逐类纠错与新增错误.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(samplegroups[0]));w.writeheader();w.writerows(samplegroups)
caseblocks=[]
for weight in [0.10,0.25,0.50,0.75,1.00]:
    changed=[x for x in samples if float(x['lambda_value'])==weight and x['prediction_changed_vs_EI']=='True']
    caseblocks.append('### λ='+f'{weight:.2f}'+'\n\n')
    if not changed:caseblocks.append('79例类别预测均与EI相同；无纠错、无新增错误。概率变化见完整CSV。\n\n');continue
    data=[]
    for x in changed:
        status='纠正EI错误' if x['corrects_EI_error']=='True' else ('EI原正确变错' if x['new_error_vs_EI']=='True' else '原错仍错、错类改变')
        data.append([x['ID'],x['true_class'],x['EI_pred'],x['D2_pred'],x['fusion_pred'],status])
    caseblocks.append(table(['正式记录ID（路径组）','真实','EI','D2','融合','变化'],data)+'\n')
write('改变预测样本明细.md','# 各固定权重相对EI改变类别的全部样本\n\n未改变类别的样本也保存在79例宽表及474行长表，未只输出有利样本。\n\n'+''.join(caseblocks))
confusions=load('各权重混淆矩阵.json')
cmtext='# 各权重混淆矩阵\n\n行=真实类别，列=预测类别，顺序固定为no_amd、dry_amd、pcv、wet_amd。\n\n'
for tag,r in confusions.items():cmtext+='## λ='+tag+'\n\n'+table(['真实\\预测']+classes,[[cl]+values for cl,values in zip(classes,r['matrix'])])+'\n'
write('各权重混淆矩阵.md',cmtext)
report=f'''# EI＋MSRA 与 DeMo-D2 固定权重离线并联融合报告

## Material Passport

- 完成时间：{datetime.now().astimezone().isoformat()}。
- 类型：已保存预测的离线算术融合；不包含新的模型训练或推理。
- 数据：既有79例开发验证记录，四类20/20/20/19；Test未访问。
- 状态：六个预设值一次性计算完成；保留λ=0.10为开发排序候选，当前暂停。
- 局限：验证集反复用于开发，患者级独立性未核实；本轮不是独立泛化验证或显著性检验。

## 1. 结论先行

**只有λ=0.10满足全部预设保护条件，但79例预测类别与EI完全相同：正确数仍67/79、纠错0例、新增错误0例。**其mAP从90.8931%到91.3662%（+0.4731个百分点），mAUC从96.1359%到96.3507%（+0.2148个百分点）。这是概率排序改善，不是准确率提高或分类纠错。

λ=0.50确实得到69/79，纠正5例EI错误、另新增3例错误；但PCV召回由85%降到75%，未通过保护条件，不能因为准确率/mS2更高就改称合格候选。λ=0.25的mAP在六个值中最高，也因dry和PCV召回下降被排除。其余权重和端点均完整报告，不追加搜索。

结果显示两分支在该开发集上存在部分样本互补，但固定融合也引入类别取舍；尚未得到同时新增纠错并通过所有保护条件的融合配置。按用户规则保留λ=0.10的排序候选，而非宣布本轮全部失败或宣布新分类模型胜出。

## 2. 缓存、检查点与来源核验

- EI缓存：`reproduction/demo_paired_screen_20261022/verified_download/prepare/baseline_validation.npz`。
- D2缓存：`reproduction/demo_gate_readout_adaptation_20261022/verified_download/run/D2/validation_step0735.npz`。
- 两者均存储float32 **logits**，shape=[79,4]。ID唯一且顺序、标签逐项相同；与正式val/anno.txt及固定类别映射一致。
- 与已有机制审计captured.npz中的EI_scores/D2_scores逐值相等，文件哈希与历史来源/精确重放回执一致。
- D2本地best_mAP.pt已CPU读取元数据及state_dict哈希，arm=D2、iteration=735；检查当前保存的全部D2验证回执，735仍为原始未舍入mAP最大点。
- D2文件SHA256：`{preflight['D2_checkpoint_sha256']}`。
- EI权重来源：`{preflight['baseline_checkpoint_provenance'][0]['remote_path']}`；历史记录SHA256为`{preflight['baseline_checkpoint_provenance'][0]['recorded_sha256']}`。本轮从来源清单、历史baseline精确复现回执和同哈希缓存交叉核对，没有重新读取服务器大权重或运行模型，不能把历史回执说成本轮服务器端重放。
- 端点EI=67/79、D2=65/79；全部七项总体指标、逐类AP/AUC/Precision/Recall/F1、mS2分量和混淆矩阵均与已存审计值及原评价函数复算一致，误差上限1e-12。若失败本应停止；本轮均通过后才计算中间权重。

详见prediction_preflight.json、端点复现及对齐核验.json、input_SHA256.json与fusion_input_SHA256.json。训练脚本、历史缓存与检查点未改动。

## 3. 预先固定协议与评价口径

配置fixed_protocol.json在融合计算前保存，λ严格为0、0.10、0.25、0.50、0.75、1.00；没有增加、细化、拟合权重。用CPU float64对原分支logits各做一次稳定Softmax，然后按p=(1−λ)p_EI+λp_D2加权。没有先融合logits，也没有对p再做Softmax或归一化。

原single_label_metrics.py的入口只接受logits并自动Softmax。为避免对已融合概率重复Softmax，本轮在新目录保留同一评价公式/类别顺序/sklearn计算，增加概率输入适配副本single_label_probability_metrics.py，历史源码不变。metric_adapter_diff.txt记录唯一的输入接口及去除raw排序分支差异；两端所有指标与原函数一致验证已通过。六个权重均通过同一概率入口一次性评价，mAP/mAUC直接用融合概率，各分类指标用同一argmax。Macro为四类等权平均。

mS2沿用已审计实现：各类Recall与Specificity的调和均值，再对四类求平均；不是Recall和Precision的F1。所有CSV百分数和百分点差有明确列名，筛选用未舍入值。保护阈值按用户提供的小数：正确数≥67、mS2≥89.2649%、Macro F1≥84.6982%、四类召回分别≥100/80/85/73.6842%；至多1e-12浮点比较容差，不修改标准。

## 4. 六个权重完整总体结果（%）

{fulltable}

Precision/Recall/F1均Macro；正确数67/79表示准确率达到基线，只有68及以上才是本79例准确率更高。端点λ=0/1仅作参照，不是可保留的中间融合候选。

## 5. 逐类保护与错误变化

{guardtable}

- λ=0.10：混淆矩阵及79个预测均与EI相同；四类AP/AUC变化在逐类指标CSV，不能把排序改善描述成新增纠错或校准改善。
- λ=0.25：纠正2例wet、损害1例dry和1例PCV，净正确数0；dry/PCV召回分别75/80%，不合格。
- λ=0.50：纠正4例wet、1例dry；新增1例dry、2例PCV错误。wet召回73.6842→94.7368%，PCV 85→75%；dry净召回维持80%。还出现2例原本就错的样本改成另一错误类别，故类别变化10例不等于纠错10例。
- λ=0.75：纠正5例、新增5例；mS2及dry/PCV召回不合格。
- λ=1.00：D2纠正5例EI错误、新增7例，正确数由67降到65；是端点复现，不当作融合成功。

随D2比例增大，当前固定点下wet召回较高，同时dry/PCV→wet错误总体增加。这是此次概率组合与样本得分的直接现象，不足以证明门控、分类器或患者关系是唯一原因，也不是独立人群的稳定规律。

## 6. 全部样本与混淆矩阵

79例逐样本预测与纠错.csv为79行宽表，含真实标签、EI/D2预测、每个λ预测及纠错/新增错误标志；逐样本各权重概率与变化_474行.csv为6×79行长表，包含每类两端及融合概率、是否只改概率而未改类别、相对D2变化。所有原正确变错和原错仍错的情况均保留。

改变预测样本明细.md逐条列出每个权重相对EI改变类别的全部正式记录ID；各权重混淆矩阵.md/.json给出六个矩阵。各权重逐类指标.csv含24行，逐类P/R/F1/AP/AUC及support；逐类纠错与新增错误.csv按真实类别说明取舍。概率数组在fixed_fusion_probabilities.npz供复核，不用于新增扫描。

## 7. 已观察事实、解释和限制

事实：λ=0.10保留了EI全部类别预测并改善mAP/mAUC；λ=0.50有净2例准确率收益，但损害PCV保护；只有0.10合格。仅凭本轮不能判定固定融合能稳定保留EI能力，也不能判定D2所有信息无用。

合理解释：D2对一些原EI错误提供有用的相对类别概率，但相同组合也会把部分原正确的dry/PCV推向wet。权重较小时，排序可变而argmax未越界。该解释是当前输出层算术现象，不证明某一内部机制因果。

限制：这79例已多轮开发、D2的735步也是在此选出；seed0探索性选择；患者级独立性尚不能证实。没有新增种子、独立患者评价、显著性证据或Test评估；概率排序改善不等同分类准确率改善，也不能直接称为论文独立创新或临床收益。

## 8. 最终建议与停止

按预定规则**仅保留λ=0.10为值得进一步研究的开发排序候选**。不把λ=0.25/0.50因某些指标更高而放宽召回要求，不追加权重取值、动态门控、损失或训练。

若未来继续，应先补齐数据独立性并另行固定独立评价协议，检验排序增益是否可重复；本轮不自动执行。当前没有同时满足保护条件并新增分类纠错的配置。交付后立即停止，等待进一步指令。
'''
write('EI与D2固定权重并联融合验证报告.md',report)
save('实验日志.json',dict(events=[
    dict(event='existing_cache_preflight_completed',time=preflight['time'],state='passed'),
    dict(event='user_fixed_protocol_frozen',time=protocol['time_frozen'],lambda_values=protocol['lambda_values']),
    dict(event='endpoints_full_metrics_reproduced',time=endpoints['time'],state='passed_before_fusion'),
    dict(event='six_weights_single_batch_completed',time=decision['time'],accepted=[0.1]),
    dict(event='report_completed_stop',time=datetime.now().astimezone().isoformat())],
    commands=['D:/python/python.exe -X utf8 '+str(P/'verify_cached_predictions.py'),
              'D:/python/python.exe -X utf8 '+str(P/'prepare_fixed_protocol.py'),
              'D:/python/python.exe -X utf8 '+str(P/'run_fixed_fusion.py'),
              'D:/python/python.exe -X utf8 '+str(P/'build_fusion_report.py')],
    model_forward_calls=0,backward_calls=0,parameter_updates=0,Test_files_read=0,server_connections=0,
    lambda_values_added_after_results=0,independence_limit='79 development cases, patient independence unresolved'))

# Serial review: source hashes, aggregate/sample logic, then claim boundaries.
checks=[]
for n in ['input_SHA256.json','fusion_input_SHA256.json']:
    for path,expected in load(n).items():assert sha(path)==expected,path
checks.append(dict(stage='信源',passed=True,evidence='All recorded historical inputs/metrics sources rehashed unchanged; D2 checkpoint and both endpoint cache arrays crosschecked. No new server or model claim.'))
arrays=np.load(P/'fixed_fusion_probabilities.npz',allow_pickle=False);ys=arrays['labels']
for row in metricrows:
    tag=f'{float(row["lambda"]):.2f}';pp=arrays['p_lambda_'+tag];pred=pp.argmax(1)
    cm=np.zeros((4,4),dtype=int)
    for true,guess in zip(ys,pred):cm[int(true),int(guess)]+=1
    assert cm.tolist()==confusions[tag]['matrix'] and int(np.trace(cm))==int(row['correct'])
    assert int(row['correct'])==67+int(row['EI_errors_corrected'])-int(row['new_errors_vs_EI'])
assert len(wide)==79 and len(samples)==474 and len(metricrows)==6
assert np.array_equal(arrays['p_lambda_0.00'].argmax(1),arrays['p_lambda_0.10'].argmax(1))
assert decision['accepted_intermediate_lambdas']==[0.1]
assert sum(x['EI_errors_corrected'] for x in samplegroups if x['lambda_value']==0.5)==5
assert sum(x['new_errors_vs_EI'] for x in samplegroups if x['lambda_value']==0.5)==3
checks.append(dict(stage='逻辑',passed=True,evidence='All six confusion matrices reconstructed directly from saved probabilities; 79/474/24-row scopes and net correct identity checked; only 0.10 passes every guard.'))
assert '不是准确率提高或分类纠错' in report and '不追加' in report and '患者级独立性未核实' in report
checks.append(dict(stage='未证实信息',passed=True,evidence='No accuracy gain claimed for 0.10; 0.50 rejected for PCV protection; no causal, Test, significance, calibration or independent-generalization claim.'))
save('完成与三级串行自审.json',dict(state='completed_stopped',time=datetime.now().astimezone().isoformat(),reviews=checks,
    accepted_lambdas=[0.1],new_correct_predictions_in_accepted_candidate=0,next_experiment_started=False))
files=[dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(P.iterdir()) if f.is_file() and f.name!='交付文件SHA256.json']
save('交付文件SHA256.json',dict(time=datetime.now().astimezone().isoformat(),files=files,manifest_excludes_itself=True))
print(json.dumps({'state':'reported_reviewed_stopped','accepted':[0.1],'accepted_correct':67,'accepted_fixes':0,'accepted_new_errors':0,'files':len(files)},ensure_ascii=False))
