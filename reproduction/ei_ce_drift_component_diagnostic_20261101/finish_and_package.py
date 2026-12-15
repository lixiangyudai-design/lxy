"""Summarize measured focus cases and package small diagnostic artifacts."""
from pathlib import Path
import csv,hashlib,json,zipfile
import numpy as np
OUT=Path(__file__).resolve().parent;DEST=OUT/'analysis'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
done=read(OUT/'capture_completed.json');summary=read(DEST/'summary.json')
rows=list(csv.DictReader((DEST/'eight_changed_records.csv').open(encoding='utf-8-sig')))
focus=[r for r in rows if r['new_error']=='True'];assert len(focus)==6
fields=['record_id','true_class','BASELINE_OCT_pred','CE147_OCT_pred','BASELINE_CFP_pred','CE147_CFP_pred',
    'BASELINE_OCT_true_minus_comp_logit','CE147_OCT_true_minus_comp_logit',
    'delta_CFP_score_margin','delta_OCT_score_margin','delta_route_margin','native_rounding_residual_margin',
    'old_route_OCT','new_route_OCT','new_error_diagnostic']
small=[{k:r[k] for k in fields} for r in focus]
with (DEST/'six_new_errors_readable.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(small)
evidence=dict(new_errors=6,all_six_branch_change_sufficient=all(r['new_error_diagnostic']=='branch_sufficient_only' for r in focus),
    OCT_margin_decreased_all_six=all(float(r['delta_OCT_score_margin'])<0 for r in focus),
    OCT_margin_change_range=[min(float(r['delta_OCT_score_margin']) for r in focus),max(float(r['delta_OCT_score_margin']) for r in focus)],
    route_margin_change_range=[min(float(r['delta_route_margin']) for r in focus),max(float(r['delta_route_margin']) for r in focus)],
    CFP_margin_change_range=[min(float(r['delta_CFP_score_margin']) for r in focus),max(float(r['delta_CFP_score_margin']) for r in focus)],
    pcv_OCT_true_vs_wet_margin_positive_to_negative=sum(r['true_class']=='pcv' and float(r['BASELINE_OCT_true_minus_comp_logit'])>0 and float(r['CE147_OCT_true_minus_comp_logit'])<0 for r in focus),
    not_all_new_errors_require_OCT_branch_top1_flip=True,
    reading='Margins use true class vs fixed posthoc competitor; not labels supplied to inference')
with (DEST/'focus_interpretation.json').open('x',encoding='utf-8') as f:json.dump(evidence,f,ensure_ascii=False,indent=2)
lines=['## Material Passport','类型：本轮真实冻结输出与固定算术干预的解释；无额外模型前向或训练。','',
    '# 本轮定位结论','',
    '**新增6例错误主要随更新后的分支分数出现，尤其是OCT读出证据；原路由输出变化单独没有改变79例中的任何预测类别。**','',
    '| 分支分数 | 路由权重 | 正确数 | 相对原基线新增错误 |','|---|---|---:|---:|',
    '| 原 | 原 | 69/79 | 0 |','| 新 | 原 | 64/79 | 6 |','| 原 | 新 | 69/79 | 0 |','| 新 | 新 | 64/79 | 6 |','',
    '两种含新分数的条件预测逐例相同；两种含原分数的条件预测逐例相同。这不是说路由的数值完全不变，而是本次权重变化没有造成这些类别翻转。','',
    '经过INT交互的CFP分支正确数50→52，OCT分支68→63。原分类头和原路由参数未更新，第一阶段分数与原始INT投影输出也完全相同；但第二阶段CLS发生变化，因此固定头的输出仍可改变。','',
    '# 六例的直接证据','',
    '6例新增错中，OCT对真类相对固定竞争类的分数变化项全部为负，范围'+str(evidence['OCT_margin_change_range'])+'；路由变化项范围'+str(evidence['route_margin_change_range'])+'。这组固定顺序的算术分解显示，OCT分数损失明显大于路由变化项；另有对称分解供复核，不把记账顺序当唯一因果。','',
    '4例PCV的OCT真类−wet分数边际由正变负，发生了明确竞争方向翻转。两条dry则不同：一条原OCT已略偏wet，靠CFP补偿维持最终正确，微调后OCT进一步恶化；另一条OCT的dry−wet边际仍为正，但已不足以抵消CFP对wet的错误支持。因此不能将6例一律描述为“OCT单分支从正确变成错误”。','',
    '| 展示名（匹配使用完整记录ID） | 真类 | OCT旧边际 | OCT新边际 | OCT变化项 | 路由变化项 |','|---|---|---:|---:|---:|---:|']
for r in focus:
    name=r['record_id'].split(',')[0].split('/')[-1]
    lines.append('| '+name+' | '+r['true_class']+' | '+' | '.join(f'{float(r[k]):+.6f}' for k in ['BASELINE_OCT_true_minus_comp_logit','CE147_OCT_true_minus_comp_logit','delta_OCT_score_margin','delta_route_margin'])+' |')
lines+=['','# 能解释和不能解释的边界','',
    '本轮可以确认：单独换回原路由不能挽回这些错误，优先继续修改路由缺乏本次证据支持；MSRA更新后的OCT表示经固定分类头读出时，dry/PCV相对wet的判别边际被削弱。',
    '本轮不能确认：究竟是随机单图训练、具体增强、辅助CE优化方向、学习率日程、样本多样性还是某个MSRA算子导致该漂移。也没有证明bag训练、蒸馏、解冻头或修改detach一定能修复。不能据此给6例制定专属权重或规则。',
    '后续重点应放在如何保护OCT分支已有判别证据及验证训练目标与聚合输入的一致性；本轮仅完成第一步，不启动第二步，不更改原69/79基线。79例为反复开发数据，结论不外推独立泛化。']
with (DEST/'定位结论与六例解释.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
with (DEST/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(DEST.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
manifest=[]
for p in sorted(OUT.rglob('*')):
    if not p.is_file() or '__pycache__' in p.parts or p.suffix in ['.zip','.partial']:continue
    assert p.stat().st_size<8*1024**2,str(p)
    manifest.append(dict(name=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)))
with (OUT/'download_manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
archive=OUT/'verified_delivery.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for row in manifest:z.write(OUT/row['name'],row['name'])
    z.write(OUT/'download_manifest.json','download_manifest.json')
receipt=dict(archive=str(archive),archive_sha256=sha(archive),bytes=archive.stat().st_size,files=len(manifest))
with (OUT/'delivery_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
print(json.dumps(dict(receipt=receipt,focus=evidence)))
