"""Summarize only verified frozen TOPCON outputs; no new input access."""
from pathlib import Path
import csv,json,hashlib
H=Path(__file__).resolve().parent
def readfile(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def table(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
for n,h in readfile(H/'server_delivery.json').items():assert sha(H/n)==h
out=H/'results'
rows=table(out/'eight_arms.csv');ede=table(out/'module_edges.csv');classes=table(out/'class_metrics_and_confusion.csv')
m={r['arm']:r for r in rows if r['group']=='all'}
assert len(m)==8 and all(int(q['N'])==229 for q in m.values())
p=table(out/'predictions.csv'); names=readfile(H/'external_protocol.json')['class_order']
assert len(p)==229 and {r['truth'] for r in p}=={names[i] for i in (0,1,3)}
full=sum(r['M111']==r['truth'] and r['M000']!=r['truth'] for r in p)
new=sum(r['M111']!=r['truth'] and r['M000']==r['truth'] for r in p)
assert full-new==int(m['M111']['correct'])-int(m['M000']['correct'])
labels=['原 EI','仅 M3','仅 M2','M2＋M3','仅 M1','M1＋M3','M1＋M2','完整方案']
body=['# TOPCON-MM 旧版 EI 三模块冻结消融','',
      '沿用 MMC-AMD 历史 EI、MSRA、均值与中位数修正、完整病例路由及全部八组历史读出；不在 TOPCON 拟合、选点或调参。',
      '229 次检查、129 位患者；正常146、dry AMD55、wet AMD28。没有 PCV 真值，原模型四类别输出完整保留，PCV 预测计为错误。',
      'Macro-F1、mAP 和 mAUC 都在有真值的三个共同类别上宏平均，mAP 和 mAUC 用原四类 Softmax 的对应概率；没有把三类重新归一化。','',
      '|组合|配置|正确数|Accuracy|Macro-F1|mAP|mAUC|PCV 预测|',
      '|---|---|---:|---:|---:|---:|---:|---:|']
for (key,r),label in zip(sorted(m.items()),labels,strict=True):
    body.append('|'+ '|'.join([key,label,r['correct']+'/'+r['N'],*(f'{100*float(r[k]):.2f}%' for k in ('Accuracy','MacroF1','mAP','mAUC')),r['PCV_output']])+'|')
body+=['',f'完整方案相对原 EI：纠正 {full} 次检查、新增 {new} 次错误，净变化 {full-new:+d}。','',
       '|完整方案对照|补回模块|纠错|新增错误|净变化|Macro-F1差（百分点）|mAP差（百分点）|配对准确率差患者聚类95%区间（百分点）|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
for r in ede:
    if r['group']=='all' and r['after']=='M111':
        body.append(f"|{r['before']}→M111|{r['added']}|{r['corrected']}|{r['new_errors']}|{r['net']}|{100*float(r['MacroF1_delta']):+.2f}|{100*float(r['mAP_delta']):+.2f}|[{100*float(r['accuracy_delta_CI_low']):+.2f}, {100*float(r['accuracy_delta_CI_high']):+.2f}]|")
body+=['','|评价范围|组合|正确数|Macro-F1|mAP|正常召回|dry AMD召回|wet AMD召回|','|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    if r['arm'] not in {'M000','M101','M111'}:continue
    cc={int(x['class_index']):float(x['Recall']) for x in classes if x['group']==r['group'] and x['arm']==r['arm']}
    body.append('|'+ '|'.join([r['group'],r['arm'],r['correct']+'/'+r['N'],f"{100*float(r['MacroF1']):.2f}%",f"{100*float(r['mAP']):.2f}%",*(f'{100*cc[k]:.2f}%' for k in (0,1,3))])+'|')
rt=readfile(H/'frozen_upstream/completed.json')
body+=['',f"服务器冻结导出 {rt['elapsed_seconds']:.2f} 秒，显存峰值 {rt['peak_allocated_bytes']/2**30:.2f} GiB。MMC-AMD Test 未读取，参数更新 0。",
       '这是共同类别的跨数据集结果。PCV 召回与 PCV/wet 区分不能评价；TOPCON 内按患者聚类，不代表跨数据集患者身份已核实。']
with (H/'TOPCON外部验证结果.md').open('x',encoding='utf-8') as f:f.write('\n'.join(body)+'\n')
with (H/'results_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p0 in sorted([H/'TOPCON外部验证结果.md',H/'server_delivery.json',*(out.glob('*'))]):
        if p0.is_file():f.write(sha(p0)+'  '+p0.relative_to(H).as_posix()+'\n')
print('\n'.join(body[:25]))