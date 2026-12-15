"""Independent CPU recomputation from downloaded arrays; no model forward."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];D=H/'verified_download'
sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
verified=read(H/'download_verification.json');assert verified['all_matched']
for n,digest in verified['SHA256'].items():assert sha(D/n)==digest,n
done=read(D/'completed.json');assert done['status']=='COMPLETE_TWO_FIXED_ARMS_STOPPED'
assert done['original_parameters_buffers_unchanged'] and done['step0_exact'] and done['trained_full_cache_exact']
assert done['development122'] is False and done['Test'] is False
split=read(H.parent/'ei_correction_calibration_protocol_20261118/split_execution.json')
cal=dict(np.load(D/'calibration97_metadata.npz',allow_pickle=False))
train=dict(np.load(D/'fit390_metadata.npz',allow_pickle=False))
assert cal['ids'].tolist()==split['calibration_ids'] and train['ids'].tolist()==split['upstream_ids']
assert not set(train['ids'])&set(cal['ids']);assert len(cal['ids'])==97 and len(train['ids'])==390
assert np.bincount(cal['labels'],minlength=4).tolist()==[25,3,22,47]
assert np.bincount(train['labels'],minlength=4).tolist()==[99,12,92,187]
for scope,m in [('fit390',train),('calibration97',cal)]:
    assert np.array_equal(np.diff(m['offsets']),m['counts'])
    assert np.all(m['counts']>=1)
    assert len(set(m['ids']))==len(m['ids'])
    assert sha(D/(scope+'_metadata.npz'))==read(D/(scope+'_cache_completed.json'))['metadata_SHA256']
outputs={'native_mean':cal['mean']};rows=[];metrics={};group=[];case=[]
basepred=cal['mean'].argmax(1);baseok=basepred==cal['labels']
max_metric_diff=0.;details={}
for name in ['DC_ONLY','MULTISPECTRAL']:
    initial=dict(np.load(D/name/'step0000_predictions.npz',allow_pickle=False))
    final=dict(np.load(D/name/'step0147_predictions.npz',allow_pickle=False))
    for a in [initial,final]:
        assert np.array_equal(a['ids'],cal['ids']) and np.array_equal(a['labels'],cal['labels'])
        for key in ['final','OCT','route','pooled']:assert np.isfinite(a[key]).all()
    for key,refkey in [('final','mean'),('OCT','OCT_mean'),('route','route'),('pooled','OCT_mean_CLS')]:
        assert np.array_equal(initial[key],cal[refkey]),(name,key)
    outputs[name]=final['final']
    history=list(csv.DictReader((D/name/'training_loss.csv').open()))
    assert len(history)==147 and [int(v['step']) for v in history]==list(range(1,148))
    assert sum(int(v['batch_N']) for v in history)==1172
    assert all(np.isfinite(float(v[k])) for v in history for k in ['loss','lr_before','first_FC_gradient_norm','last_FC_gradient_norm','gain_min','gain_max'])
    assert all(float(v['last_FC_gradient_norm'])>0 for v in history)
    assert float(history[0]['first_FC_gradient_norm'])==0 and any(float(v['first_FC_gradient_norm'])>0 for v in history[1:])
    details[name]={'steps':147,'row_visits':1172,'first_loss':float(history[0]['loss']),'last_loss':float(history[-1]['loss']),
        'gain_min_during_training':min(float(v['gain_min']) for v in history),'gain_max_during_training':max(float(v['gain_max']) for v in history),
        'first_inner_nonzero_gradient_step':next(int(v['step']) for v in history if float(v['first_FC_gradient_norm'])>0)}
histories=[list(csv.DictReader((D/v/'training_loss.csv').open())) for v in ['DC_ONLY','MULTISPECTRAL']]
assert [(r['batch_N'],r['lr_before']) for r in histories[0]]==[(r['batch_N'],r['lr_before']) for r in histories[1]]
for name,z in outputs.items():
    m=evaluate(z,cal['labels'])['metrics']['softmax'];metrics[name]=m
    pred=z.argmax(1);ok=pred==cal['labels']
    row={'condition':name,'N':97,'correct':int(ok.sum()),'corrections_vs_native':int((ok&~baseok).sum()),'new_errors_vs_native':int((~ok&baseok).sum()),
        **{k:m[k] for k in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']},
        'dry_to_wet':int(((cal['labels']==1)&(pred==3)).sum()),'PCV_to_wet':int(((cal['labels']==2)&(pred==3)).sum()),
        'changed_predictions':int((pred!=basepred).sum()),'changed_logit_rows':int(np.any(z!=cal['mean'],axis=1).sum()),
        'max_logit_difference':float(np.abs(z.astype(float)-cal['mean']).max())}
    rows.append(row)
    server=[v for v in done['metrics'] if v['condition']==name and v['step']==(0 if name=='native_mean' else 147)][0]
    for key in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']:
        diff=abs(server[key]-m[key]);max_metric_diff=max(max_metric_diff,diff);assert diff<1e-12,(name,key,diff)
    assert server['correct']==row['correct']
    for groupname,mask in [('single_OCT',cal['counts']==1),('multiple_OCT',cal['counts']>1)]:
        group.append(dict(condition=name,group=groupname,N=int(mask.sum()),correct=int((ok&mask).sum()),accuracy=float(ok[mask].mean()),
            corrections=int((ok&~baseok&mask).sum()),new_errors=int((~ok&baseok&mask).sum()),prediction_changes=int(((pred!=basepred)&mask).sum()),
            class_support=json.dumps(np.bincount(cal['labels'][mask],minlength=4).tolist()),
            full_macro_AP_AUC_status='NOT_COMPUTED_FOR_SUBGROUP_TO_AVOID_UNDEFINED_ABSENT_CLASS'))
    for i,rid in enumerate(cal['ids']):
        if name!='native_mean' and pred[i]!=basepred[i]:
            y=int(cal['labels'][i]);case.append(dict(condition=name,record_id=str(rid),K=int(cal['counts'][i]),true_class=CLASS_NAMES[y],
                baseline_prediction=CLASS_NAMES[basepred[i]],new_prediction=CLASS_NAMES[pred[i]],
                change='CORRECTED' if ok[i] and not baseok[i] else 'NEW_ERROR' if not ok[i] and baseok[i] else 'CHANGED_WRONG_CLASS',
                baseline_logits=json.dumps(cal['mean'][i].tolist()),new_logits=json.dumps(z[i].tolist())))
dcok=outputs['DC_ONLY'].argmax(1)==cal['labels'];muok=outputs['MULTISPECTRAL'].argmax(1)==cal['labels']
comparison={'multi_corrections_vs_DC':int((muok&~dcok).sum()),'multi_new_errors_vs_DC':int((~muok&dcok).sum()),
    'multi_changed_predictions_vs_DC':int((outputs['MULTISPECTRAL'].argmax(1)!=outputs['DC_ONLY'].argmax(1)).sum())}
table('独立复算完整指标.csv',rows);table('单OCT与多OCT分组结果.csv',group)
if case:table('预测类别变化样本.csv',case)
save('independent_verification.json',dict(status='PASS',input_hashes_matched=True,ID_label_class_order_verified=True,
    train_N=390,calibration_N=97,train_calibration_intersection=0,max_metric_difference=max_metric_diff,
    both_steps=147,row_visits_per_arm=1172,step0_bitwise_equal=True,comparison= comparison,gradient_and_gain=details,
    original_state_SHA256=done['source_state_SHA256'],Test=False,development122=False,model_forward=False))
save('recomputed_complete_metrics.json',metrics)
def pc(x):return f'{100*x:.4f}%'
names={'native_mean':'原EI＋多OCT均值','DC_ONLY':'DC-only匹配对照','MULTISPECTRAL':'FcaNet top16'}
lines=['# FcaNet 两组147步短程对照报告','',
    '本次执行已完成并停止。仅运行预先固定的 DC-only（top1）和多频率（top16）两组，每组147次优化器调用。训练390条唯一记录，采用现有748行类别平衡记录；两组批次、随机种子、学习率和初始化相同。每组实际访问1172行（含一次4条尾批），重复采样不增加独立病例。','',
    '## 结果','', '| 条件 | 正确数 | mAP | mAUC | Macro-F1 | mS2 | 纠错／新增错误 |', '|---|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {names[r['condition']]} | {r['correct']}/97 | {pc(r['mAP'])} | {pc(r['mAUC'])} | {pc(r['F1'])} | {pc(r['mS2'])} | {r['corrections_vs_native']}／{r['new_errors_vs_native']} |")
lines += ['', '纠错和新增错误均相对原EI＋多OCT均值；完整Precision、Recall、Accuracy、四类AP/AUC和混淆矩阵见配套CSV及JSON。mAP/mAUC使用同一评价函数的Softmax概率口径，Macro-F1等按类别等权。', '', '### 四类召回率', '', '| 条件 | no_amd（25例） | dry_amd（3例） | pcv（22例） | wet_amd（47例） |', '|---|---:|---:|---:|---:|']
for name,m in metrics.items():lines.append('| '+names[name]+' | '+' | '.join(pc(v) for v in m['recall'])+' |')
lines += ['', f"top16相对DC-only纠正{comparison['multi_corrections_vs_DC']}例，新增{comparison['multi_new_errors_vs_DC']}例错误，预测类别不同{comparison['multi_changed_predictions_vs_DC']}例。", '', '## 接入、监督与工程核验', '',
    '当前来源是新390条训练链路的原始EI，不含MSRA或此前第二、第三模块。不能与旧79例模型直接横向合并成绩。所有原EI参数和缓冲区冻结并保持eval；保留INT、原分类头、原路由公式及全部OCT的均值池化。原路由数值随修改后的OCT特征自然重算，未人为固定旧路由输出。', '',
    '新增门控位于第二阶段OCT末个Transformer块之前，仅作用于1024个空间Patch，输入网格32×32、维度768；CLS、4个register和INT旁路。768→48→768共享形状MLP，各73728个可训练参数；每组另有786432个固定DCT系数。top1为归一化DC描述符，top16沿用作者频率选择。不是FFT，也不是每通道都计算16个频率。', '',
    '末层零初始化，增益2×sigmoid，使第0步严格恒等。训练390条和校准97条的冻结缓存读出先与原完整模型逐值核验；两组第0步97条的最终分数、OCT分数、路由、均值CLS全部差值为0。训练终点又对固定8条训练记录核对完整模型前向与缓存尾段读出，差值为0。未放宽误差标准。', '',
    '原EI最终融合分数的detach保留，因此本次由原第二阶段OCT辅助交叉熵训练门控，权重1；没有另行连接融合损失。被冻结的末Transformer块、LayerNorm和分类头允许梯度经过，但其参数不更新。SGD学习率0.001、动量0.95、权重衰减0.0001，沿用94步预热和4700步余弦日程；本次只执行147步。第一步学习率为0，末FC已获非零梯度；前FC在首个有效更新后才获非零梯度，符合零初始化链式求导。', '',
    '使用固定eval预处理和逐图末块前FP32缓存；这是冻结前缀的适配实验，不是原随机数据增强训练的完全重跑。没有改变正式标注或原源码，没有训练MSRA或原路由。', '',
    f"两组原模型状态前后SHA256均为 `{done['source_state_SHA256']}`。原检查点SHA256为 `{done['source_checkpoint_SHA256']}`。原模型梯度均为None，固定DCT缓冲区不变；损失与新增参数梯度有限。下载文件哈希全部核对，独立CPU指标复算最大差为{max_metric_diff:.16g}。", '',
    '## 实测资源与完整性', '',
    f"服务器GPU：{done['GPU']}。任务总耗时{done['elapsed_seconds']:.2f}秒，含缓存、核验、训练、评价与哈希。PyTorch峰值allocated显存{done['peak_allocated_bytes']/1024**3:.3f} GiB，不等于整卡reserved显存。"]
freeze=read(D/'freeze_checks.json')
for name in ['DC_ONLY','MULTISPECTRAL']:
    f=freeze[name];d=details[name]
    lines.append(f"- {names[name]}：训练至完成终点核验及保存共{f['training_seconds']:.2f}秒；前FC首次非零梯度第{d['first_inner_nonzero_gradient_step']}步，训练观测增益范围[{d['gain_min_during_training']:.6f}, {d['gain_max_during_training']:.6f}]；检查点SHA256 `{f['checkpoint_SHA256']}`。")
lines += ['', '训练与校准前缀大缓存只保存在服务器系统盘，未重复下载；其路径、形状、文件哈希见fit390_cache_completed.json和calibration97_cache_completed.json。预测、元数据、日志和两个终点门控权重已下载并核验。', '', '## 结论与边界', '']
base,dc,mu=rows
if comparison['multi_corrections_vs_DC']==0 and comparison['multi_new_errors_vs_DC']==0:
    lines.append('两种描述符未产生额外的最终分类差异；本次结果不能证明非DC频率提供了超过DC-only的分类纠错价值。即使排序指标不同，也须与分类改善分开陈述。')
elif mu['correct']<=dc['correct'] or mu['mAP']<=dc['mAP']:
    lines.append('多频率版本相对匹配DC-only未形成正确数和mAP同时改善的结果，收益存在取舍；当前不应宣称频域机制优越或确定为新创新点。')
else:
    lines.append('多频率版本在本次固定预算下同时超过DC-only的正确数和mAP，可保留为后续评审候选；仍需检查逐类损害和独立评价，不能据单组实验宣称频域机制已经成立。')
lines += ['','本次97条用于既有校准和诊断，已被查看；患者级独立性仍未核实，dry仅3条。没有读取或运行development122或Test，没有追加配置、随机种子、训练步数或中间检查点选择。一次短程实验不证明更长训练必然无效，也不提供追加训练授权。本轮到此停止。', '', '实际文件：protocol_locked.json固定方案；verified_download保存服务器回执与原始预测；独立复算完整指标.csv、单OCT与多OCT分组结果.csv和recomputed_complete_metrics.json可直接复算本表；有类别变化时另存预测类别变化样本.csv。']
with (H/'FcaNet短程匹配对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
manifest=[]
for p in sorted(H.rglob('*')):
    if p.is_file() and not p.name.startswith(('request_','receipt_','snapshot_')) and p.name!='SHA256SUMS.txt' and '__pycache__' not in p.parts:
        manifest.append(sha(p)+'  '+str(p.relative_to(H)).replace('\\','/'))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(manifest)+'\n')
print(json.dumps({'status':'VERIFIED_REPORTED_STOPPED','metrics':rows,'vs_DC':comparison},ensure_ascii=False,indent=2))
