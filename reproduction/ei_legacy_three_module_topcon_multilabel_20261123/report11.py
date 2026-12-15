"""Produce the final results only once the eight-arm sealed evaluation is complete."""
from pathlib import Path
import csv,json,hashlib
H=Path(__file__).resolve().parent
def load(n):return json.loads((H/n).read_text(encoding='utf-8-sig'))
def table(n):
 with (H/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
s=load('split_receipt.json');m=load('adaptation_lock.json');u=load('frozen_upstream/completed.json')
assert len(s['labels'])==11 and not m['test_labels_used_during_fit'] and u['all_frozen']
A={r['arm']:r for r in table('test_all_8_metrics.csv')};P=table('test_all_11_labels.csv');E=table('test_module_edges.csv')
assert len(A)==8 and len(P)==88 and len(E)==12
L=['# TOPCON-MM 全 11 标签冻结适配与消融','',
   '所有能按官方命名精确配对且 CFP 与 OCT 标签一致的 798 次检查纳入；不能可靠配对的 722 个 CFP 和 62 个 OCT 检查键没有人为配对。患者划分 138／30／30，检查数 557／119／122；每个集合覆盖全部 11 个标签。',
   '这组研究是新任务上的冻结特征迁移：保留源 EI、MSRA 权重和原交互，重新适配目标集 11 标签分类头；M2 保留均值加中心化中位数结构，M3 保留锚点、分数与 CLS 残差、病例级选择三部分，按二元交叉熵适配。不是旧四分类器直接迁移，也不是整网重新训练。分类头拟合只使用训练集；路由使用训练内按患者划分的折外分类分数。验证集只定阈值，封存所有八组结果后再计算最终测试指标。',
   '完整标签集合准确率要求 11 个输出全部与真值一致；排序指标使用独立 Sigmoid 概率，无事后选阈值。PCV 不属于 TOPCON 标签。','',
   '|组别|标签集合完全正确|集合准确率|Macro-P|Macro-R|Macro-F1|Micro-F1|mAP|mAUC|mS2|宏特异度|Hamming损失|',
   '|---|'+'---:|'*11]
fmt=lambda v:f'{100*float(v):.2f}%'
for arm,r in sorted(A.items()):
 L.append('|'+ '|'.join([arm,r['exact']+'/'+r['N'],*(fmt(r[k]) for k in ('ExactAccuracy','MacroPrecision','MacroRecall','MacroF1','MicroF1','mAP','mAUC','mS2','MacroSpecificity','HammingLoss'))])+'|')
L+=['','|对照|整条检查纠正|新增整条错误|标签位纠正|标签位新增错误|','|---|---:|---:|---:|---:|']
for r in E:
 if r['after']=='M111':L.append('|'+ '|'.join([r['before']+'→M111',r['exam_corrected'],r['exam_new_errors'],r['label_corrected'],r['label_new_errors']])+'|')
L+=['','|病理标签|测试阳性检查|原 EI F1|完整 F1|原 EI AP|完整 AP|原 EI 召回|完整召回|','|---|---:|---:|---:|---:|---:|---:|---:|']
for n in s['labels']:
 a,b=(next(r for r in P if r['arm']==arm and r['label']==n) for arm in ('M000','M111'))
 L.append('|'+ '|'.join([n,a['positives'],fmt(a['F1']),fmt(b['F1']),fmt(a['AP']),fmt(b['AP']),fmt(a['Recall']),fmt(b['Recall'])])+'|')
L+=['',f"冻结 GPU 导出共 {u['elapsed_seconds']:.2f} 秒。源权重没有更新；适配阶段只拟合新读出。未访问 MMC-AMD 正式 Test。",
   '这是单个按患者隔离划分的结果。RVO 的测试阳性只有 3 次检查，来自 2 位患者；少数标签的单次表现不宜写成稳定结论。']
with (H/'TOPCON全部11标签泛化报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
with (H/'result_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for name in ('adapt11.py','split_receipt.json','code_lock.json','cohort.json','experiment_protocol.json','delivery.json','adaptation_lock.json','sealed_test_logits.npz','fitted_heads.npz','test_all_8_metrics.csv','test_all_11_labels.csv','test_module_edges.csv','test_predictions.csv','TOPCON全部11标签泛化报告.md'):
  f.write(sha(H/name)+'  '+name+'\n')
print('\n'.join(L[6:16]))