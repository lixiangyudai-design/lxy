"""Write only actual verified results; no fitting, scoring or model inference."""
from pathlib import Path
import csv,hashlib,json
from datetime import datetime,timezone,timedelta
H=Path(__file__).resolve().parent.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
 v=read(H/'independent_verification_20261108.json');source=read(H/'verified_download/completed.json');done=read(H/'probe_completed.json');gate=read(H/'gate.json');full=read(H/'full_metrics.json')
 assert v['internal_gate']['passed']==gate['passed'] and done['state']=='completed'
 rows=list(csv.DictReader((H/'metrics.csv').open(encoding='utf-8-sig')));m=full['internal_development122']
 labels={'CURRENT_BASELINE':'当前冻结基线','PREVIOUS_CLS':'已有CLS读出','PREVIOUS_CLS_LOCAL':'已有CLS＋均值/协方差','ADJACENCY':'新增空间邻接读出','SHUFFLED_ADJACENCY':'打乱空间位置对照'}
 timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
 text=['# 空间邻接读出的增量判别信息检验',f'\n完成时间：{timestamp}。实际执行：33346一次冻结响应图导出、本地两个诊断读出各200次更新；旧CLS与旧统计端点复用，无重训。',
 '\n## 检验的问题',
 '本次只检验：四个冻结类别方向响应在相邻Patch间的联合变化，能否在CLS及均值/协方差之外增加可用分类信息。原Transformer/MSRA本来就处理空间信息，因此不预设“原模型丢失空间关系”。响应也不是独立训练、校准过的Patch疾病概率。',
 '\n保持原EI、MSRA、INT、原分类头、第二模块稳健读出不变。新统计为水平/垂直邻接交叉乘积，两模态64值；原排列和图内打乱只影响新增统计，原EI没有接收打乱输入。两个新读出均6516参数、零初始化，固定同一488拟合/122内部开发记录、fit-only标准化、类别平衡CE、Adam学习率0.001、200次全批更新，无中间选点或搜索。',
 '\n## 输入来源与冻结核验',
 f'原模型state277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc。610训练记录、79验证记录的ID、标签、候选数、CLS、分支分数、路由、最终输出与原缓存逐值一致，旧28值统计也逐值一致；参数与缓冲区前后哈希相同、原梯度None、全部eval。冻结提取实测{source["elapsed_seconds"]:.3f}秒，峰值预留{source["peak_reserved_bytes"]/2**30:.3f}GiB。未下载大权重、未访问Test。',
 '\n## 122例内部开发结果',
 '| 条件 | 正确数 | mAP% | mAUC% | mS2% | Macro-F1% | 相对基线纠错/新增错误 |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for name,title in labels.items():
  r=next(r for r in rows if r['split']=='internal_development122' and r['arm']==name)
  text.append(f'|{title}|{r["correct"]}/122|{float(r["mAP"])*100:.4f}|{float(r["mAUC"])*100:.4f}|{float(r["mS2"])*100:.4f}|{float(r["MacroF1"])*100:.4f}|{r["fixes"]}/{r["new_errors"]}|')
 text += ['\n## 新增信息是否带来专属纠错']
 for c in v['comparisons']:text.append(f'- 原排列相对{labels[c["reference"]]}：预测类别变化{c["prediction_changes"]}例，纠正{c["corrections"]}例，新增错误{c["new_errors"]}例。')
 text += ['\n打乱对照的正确数更高不代表应采用打乱，也不能据单次试验认定空间关系有害；它首先是一个反证：本次新增读出没有展示依赖真实邻接关系的专属分类收益。不得将负对照事后选为新模块、追加79例筛查或改动原来的接受条件。']
 text += ['\n逐类召回（no_amd/dry/PCV/wet）：']
 for name,title in labels.items():text.append('- '+title+'：'+' / '.join(f'{x*100:.4f}%' for x in m[name]['recall'])+'。')
 text += ['\n## 预先条件与决策']
 for k,value in gate['checks'].items():text.append(f'- {k}：{value}')
 if not gate['passed']:
  text += ['\n**NO-GO：这套固定邻接统计＋线性读出未通过增量信息筛查，不推进为第三模块。** 依据是上述完整对照与类别保护条件，不按个别指标上涨或单个案例改结论。按协议未计算训练后候选的79例结果，原70/79基线保留；不追加训练、种子、阈值或结构。']
 else:
  text += ['\n内部开发门槛通过。79例的完整固定端点结果与条件见full_metrics.json及gate.json；这只能支持开发研究，不构成独立泛化或创新成立结论。']
 text += ['\n## 证据边界',
 '上游EI和MSRA使用过全部610训练记录，122只是读出拟合阶段留出的内部开发记录，不是OOF；其dry仅4例，患者映射未知。79例也已反复开发。不能据此作显著性、患者级独立泛化或临床病灶机制结论。',
 '\n本次结果仅针对原fc四个方向、低阶邻接统计和固定200步线性诊断读出；不能证明所有空间信息没有用，也不能证明具体病灶缺失。没有为了产生第三模块而自动设计新结构。',
 '\n端点及softmax指标已独立重建复算，归一化仅用488拟合记录；来源、逻辑、未证实信息由当前主智能体串行自审。没有子智能体、额外GPU训练或自动关机。服务器保持开启。']
 with (H/'空间邻接读出验证报告_20261108.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text)+'\n')
 perclass=[]
 for split,arms in full.items():
  for name,metric in arms.items():
   for k,c in enumerate(['no_amd','dry_amd','pcv','wet_amd']):perclass.append(dict(split=split,arm=name,category=c,N=metric['class_support'][k],AP=metric['class_AP'][k],AUC=metric['class_AUC'][k],Precision=metric['class_precision'][k],Recall=metric['recall'][k],F1=metric['class_F1'][k]))
 with (H/'per_class_metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(perclass[0]));w.writeheader();w.writerows(perclass)
 save('execution_completion_20261108.json',dict(time=timestamp,state='completed',internal_gate_passed=gate['passed'],candidate79_evaluated=gate['candidate79_evaluated'],original_model_updates=0,new_diagnostic_head_updates_each=200,new_arms=2,old_control_updates=0,no_Test=True,no_search=True,next='STOP_WAIT_USER',report='空间邻接读出验证报告_20261108.md'))
 with (H/'result_SHA256SUMS_20261108.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.rglob('*')):
   if p.is_file() and p.name not in ['ssh_receipts.jsonl','result_SHA256SUMS_20261108.txt']:f.write(f'{sha(p)}  {p.relative_to(H)}\n')
 print(json.dumps(dict(report=str(H/'空间邻接读出验证报告_20261108.md'),internal_gate_passed=gate['passed'])))

if __name__=='__main__':main()
