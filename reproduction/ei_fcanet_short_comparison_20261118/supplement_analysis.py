"""Complete subgroup metrics and interpretation from saved outputs only."""
from pathlib import Path
import json,sys,csv,hashlib,datetime
import numpy as np
H=Path(__file__).resolve().parent;D=H/'verified_download';sys.path.insert(0,str(H.parents[1]))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
cal=dict(np.load(D/'calibration97_metadata.npz',allow_pickle=False))
outputs={'native_mean':cal['mean']}
for name in ['DC_ONLY','MULTISPECTRAL']:outputs[name]=np.load(D/name/'step0147_predictions.npz',allow_pickle=False)['final']
rows=[];classrows=[]
for name,z in outputs.items():
    for group,mask in [('single_OCT',cal['counts']==1),('multiple_OCT',cal['counts']>1)]:
        # Both actual subsets contain all four classes; the unified function applies.
        assert set(cal['labels'][mask].tolist())=={0,1,2,3}
        m=evaluate(z[mask],cal['labels'][mask])['metrics']['softmax']
        rows.append(dict(condition=name,group=group,N=int(mask.sum()),correct=int((z[mask].argmax(1)==cal['labels'][mask]).sum()),
            **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},confusion_matrix=json.dumps(m['confusion_matrix'])))
        for c,cls in enumerate(CLASS_NAMES):
            classrows.append(dict(condition=name,group=group,class_name=cls,support=m['class_support'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c]))
for filename,data in [('单OCT与多OCT完整指标.csv',rows),('单OCT与多OCT逐类指标.csv',classrows)]:
    with (H/filename).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
# Correct the initial summary status before delivery; no historical experiment file is edited.
p=H/'单OCT与多OCT分组结果.csv'
data=list(csv.DictReader(p.open(encoding='utf-8-sig')))
for r in data:r['full_macro_AP_AUC_status']='COMPUTED_FROM_ALL_FOUR_CLASSES_SEE_FULL_SUBGROUP_METRICS'
with p.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
report=H/'FcaNet短程匹配对照报告.md'
with report.open('a',encoding='utf-8') as f:
    f.write('''
### 纠错与退化的具体解释

top16的3例纠错全部是PCV由wet转为PCV，2例新增错误全部是wet转为PCV。DC-only纠正其中1例PCV，也损害相同的2例wet。top16相对DC-only多纠正2例PCV，没有额外新增错误。这支持“本次多频率版本比匹配DC对照更好”的局部观察，但不等于整体优于原EI基线。

相对原EI基线，top16的PCV召回率从50%升至63.6364%，wet召回率从82.9787%降至78.7234%。同时PCV的AP从77.1576%降至75.0436%，AUC从91.0909%降至90.1818%；wet的AP略升，但AUC下降。因此不能把净多判对1例写成所有类别判别与排序均改善。OCT辅助交叉熵在校准集也由0.500365增至0.569433。

这些类别变化均发生在PCV/wet边界，尚不能证明找到了病灶或新增了稳定的非DC判别信息；门控响应幅度、训练更新方向和后续原路由共同作用，不能仅凭top16优于top1就认定收益的唯一原因。报告不据此修改损失、学习率或训练时长。

单OCT子集54条，多OCT子集43条；两者实际均有四类，因此已使用同一评价函数补齐完整分组指标。单OCT正确数保持44/54（1纠错、1新增错误），多OCT由33/43变为34/43（2纠错、1新增错误）。分组内dry各仅2条和1条，统计解释须谨慎。

最终决策：接口和训练执行审计通过；整体方法优越性尚未成立。可保留这次多频率对照作为局部线索，但当前不以它替换原基线，也不继续扩展或自动启动训练。下一步是否值得独立验证，应由研究者结合mAP下降和wet损害审阅决定。
''')
done=json.loads((D/'completed.json').read_text())
log={'status':'COMPLETED_AND_STOPPED','finalized_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'actual_remote_commands_recorded_in':'request_*.json and receipt_*.json','remote_source_files_verified_count':len(done['input_SHA256']),
    'remote_source_SHA256':done['input_SHA256'],'downloaded_files':json.loads((H/'download_verification.json').read_text())['SHA256'],
    'local_analysis_inputs':[str(D/'calibration97_metadata.npz')]+[str(D/v/'step0147_predictions.npz') for v in ['DC_ONLY','MULTISPECTRAL']],
    'subgroup_metrics_recomputed':True,'new_forward_in_local_analysis':False,'additional_training':False,'Test':False,'development122':False}
with (H/'执行完成与复核日志.json').open('x',encoding='utf-8') as f:json.dump(log,f,ensure_ascii=False,indent=2)
manifest=[]
for p in sorted(H.rglob('*')):
    if p.is_file() and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts:
        manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(H)).replace('\\','/'))
with (H/'SHA256SUMS.txt').open('w',encoding='utf-8') as f:f.write('\n'.join(manifest)+'\n')
assert all(hashlib.sha256((H/line.split('  ',1)[1]).read_bytes()).hexdigest()==line.split('  ',1)[0] for line in manifest)
print(json.dumps({'status':'ALL_DELIVERABLES_VERIFIED_STOPPED','subgroups':rows,'source_files_verified':len(done['input_SHA256'])},ensure_ascii=False))
