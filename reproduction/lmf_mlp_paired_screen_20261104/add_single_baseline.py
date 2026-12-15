"""Read-only saved-output recomputation; add the EI+MSRA single-OCT reference."""
from pathlib import Path
import csv,hashlib,importlib.util,json
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];D=H/'verified_download'
OUT=H/'single_baseline_supplement_20261104';OUT.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
inputs={}
def arr(p):
 inputs[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (OUT/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (OUT/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
refp=H.parent/'lmf_integration_zero_train_20261104/verified_download/baseline_reproduction.npz'
ref=arr(refp);expected=read(H.parent/'lmf_integration_zero_train_20261104/verified_download/remote_output_manifest.json')['files']['baseline_reproduction.npz']['sha256'];assert sha(refp)==expected
metricfile=ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py';inputs[str(metricfile)]=sha(metricfile)
spec=importlib.util.spec_from_file_location('metrics',metricfile);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
models=[('EI＋MSRA（单OCT）','既有',dict(ids=ref['ids'],labels=ref['labels'],scores=ref['single'])),('EI＋MSRA＋均值池化','既有',dict(ids=ref['ids'],labels=ref['labels'],scores=ref['mean']))]
done=read(D/'completed.json');inputs[str(D/'completed.json')]=sha(D/'completed.json')
for name in ['LMF','MLP']:
 step=done['groups'][name]['selected_step'];models.append((name+'（mAP选中）',step,arr(D/name/f'validation_step{step:04d}.npz')))
for name in ['LMF','MLP']:models.append((name+'（终点）',1470,arr(D/name/'validation_step1470.npz')))
names=mm.CLASS_NAMES;keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'];rows=[];perclass=[];changes=[];results={};delta=[]
bp={'single':ref['single'].argmax(1),'mean':ref['mean'].argmax(1)};y=ref['labels']
for title,step,z in models:
 assert np.array_equal(z['ids'],ref['ids']) and np.array_equal(z['labels'],y)
 m=mm.evaluate(z['scores'],y)['metrics']['softmax'];pred=z['scores'].argmax(1);correct=int((pred==y).sum());results[title]=dict(step=step,metrics=m,correct=correct)
 row=dict(model=title,step=step,**{k:m[k]*100 for k in keys},correct=correct)
 for base in ['single','mean']:
  fix=(bp[base]!=y)&(pred==y);err=(bp[base]==y)&(pred!=y)
  row['corrected_vs_'+base]=int(fix.sum());row['new_errors_vs_'+base]=int(err.sum())
  assert row['corrected_vs_'+base]-row['new_errors_vs_'+base]==correct-int((bp[base]==y).sum())
 rows.append(row)
 for k,c in enumerate(names):perclass.append(dict(model=title,step=step,category=c,support=m['class_support'][k],AP=m['class_AP'][k]*100,AUC=m['class_AUC'][k]*100,Precision=m['class_precision'][k]*100,Recall=m['recall'][k]*100,F1=m['class_F1'][k]*100,confusion_row=json.dumps(m['confusion_matrix'][k])))
 for i,rid in enumerate(ref['ids']):changes.append(dict(model=title,step=step,record_id=str(rid),true_class=names[y[i]],single_prediction=names[bp['single'][i]],mean_prediction=names[bp['mean'][i]],prediction=names[pred[i]],corrected_vs_single=bool(bp['single'][i]!=y[i] and pred[i]==y[i]),new_error_vs_single=bool(bp['single'][i]==y[i] and pred[i]!=y[i]),corrected_vs_mean=bool(bp['mean'][i]!=y[i] and pred[i]==y[i]),new_error_vs_mean=bool(bp['mean'][i]==y[i] and pred[i]!=y[i])))
assert rows[0]['correct']==67 and rows[1]['correct']==69
for row in rows[2:]:
 for b in rows[:2]:delta.append(dict(model=row['model'],step=row['step'],reference=b['model'],**{k+'_pp':row[k]-b[k] for k in keys},correct_difference=row['correct']-b['correct']))
table('完整指标对比_含EI_MSRA单图.csv',rows);table('相对两种基线的百分点差.csv',delta);table('逐类指标.csv',perclass);table('逐样本双基线对照.csv',changes)
lines=['|模型|步数|mAP|mAUC|mS2|Macro Precision|Macro Recall|Macro F1|Accuracy|正确数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append('|'+str(r['model'])+'|'+str(r['step'])+'|'+('|'.join(f'{r[k]:.4f}' for k in keys))+f"|{r['correct']}/79|")
text='''# EI＋MSRA单图基线补充对照

本补充只读同版本、同79例已核验的single/mean原始logits与本轮LMF/MLP预测，并用统一评价函数重新计算；未运行模型、训练、选新检查点或访问Test。mAP/mAUC均使用Softmax概率；Precision/Recall/F1为Macro。原报告和历史文件保持不变。

## 完整对比（百分数）

'''+ '\n'.join(lines)+'\n\n## 两层基线各自的用途\n\nEI＋MSRA单OCT保留最初输入策略，用于说明新方案相对既有MSRA模型的整体变化。EI＋MSRA＋多OCT均值池化是本轮新分类头直接使用的特征基线，用于判断换头是否在已有多图收益上进一步改善。两者都应列出，但当前LMF和MLP使用的是多OCT均值特征，不可标成单图条件下的严格单因素对照。\n\n'
for r in rows[2:4]:
 ds=r['mAP']-rows[0]['mAP'];dm=r['mAP']-rows[1]['mAP']
 text+=f"{r['model']}：相对EI＋MSRA单图，mAP {ds:+.4f}个百分点、正确数{r['correct']-67:+d}例；相对均值池化，mAP {dm:+.4f}个百分点、正确数{r['correct']-69:+d}例。相对单图纠正{r['corrected_vs_single']}例、新增{r['new_errors_vs_single']}例错误；相对均值纠正{r['corrected_vs_mean']}例、新增{r['new_errors_vs_mean']}例错误。\n\n"
text+='新增单图对照不改变NO-GO结论：LMF相对两层基线的mAP和正确数均下降；MLP虽然个别排序指标有取舍，但分类正确数也下降。选点仍为预先固定的最高未舍入验证mAP，未改为选Accuracy较高时点。79例为反复使用的开发验证集，不代表独立泛化。\n'
with (OUT/'加入EI_MSRA单图基线的补充报告.md').open('x',encoding='utf-8') as f:f.write(text)
save('复核与来源.json',dict(input_SHA256=inputs,aligned_records=79,class_order=list(names),single_baseline_correct=67,mean_baseline_correct=69,head_selection_unchanged=True,no_forward=True,no_training=True,no_Test=True,original_reports_unchanged=True,results=results))
with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(OUT.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
print(json.dumps(dict(state='COMPLETED',rows=rows,output=str(OUT)),ensure_ascii=False))
