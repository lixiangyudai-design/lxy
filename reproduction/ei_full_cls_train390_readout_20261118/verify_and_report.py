"""Audit saved heads and predictions, then report without new fitting/search."""
from pathlib import Path
import json,csv,sys,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
_blas_limit=threadpool_limits(limits=1)  # Match the original fixed fitting path exactly.
H=Path(__file__).resolve().parent;R=H.parents[1]
S=H.parent/'ei_correction_calibration_protocol_20261118'
sys.path.insert(0,str(R/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,value):
    with (H/name).open('x',encoding='utf-8') as f:f.write(value)
def save(name,value):write(name,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
def table(name,values):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)

p=read(H/'protocol_locked.json');summary=read(H/'fit_completed.json');source=read(H/'source_manifest.json')
export=read(H/'verified_download/export_completed.json')
metrics=rows(H/'完整指标.csv');pc=rows(H/'逐类指标与混淆矩阵.csv')
predictions={scope:dict(np.load(H/(scope+'_predictions.npz'),allow_pickle=False)) for scope in ['fit390','calibration97']}
raw={'fit390':dict(np.load(H/'verified_download/train390_outputs.npz',allow_pickle=False)),
     'calibration97':dict(np.load(S/'verified_download/calibration97_outputs.npz',allow_pickle=False))}
assert all(sha(Path(q))==digest for q,digest in source['input_SHA256'].items())
recalc=[]
for row in metrics:
    scope=row['scope'];condition=row['condition'];z=predictions[scope];y=z['labels'];values=z[condition]
    assert np.array_equal(z['ids'],raw[scope]['ids']) and np.array_equal(y,raw[scope]['labels'])
    if condition=='original_mean_reference':assert np.array_equal(values,raw[scope]['mean'])
    else:
        h=dict(np.load(H/(condition+'_head.npz'),allow_pickle=False))
        keys=['CFP','OCT_mean'] if condition=='SCORE8_RIDGE' else ['CFP_CLS','OCT_mean_CLS']
        x=np.concatenate([raw[scope][k] for k in keys],axis=1).astype(np.float64)
        own=((x-h['feature_center'])/h['feature_scale'])@h['weight']+h['bias']
        assert np.array_equal(own,values)
        fitx=np.concatenate([raw['fit390'][k] for k in keys],axis=1).astype(np.float64)
        assert np.array_equal(h['feature_center'],fitx.mean(0))
        assert np.array_equal(h['feature_scale'],fitx.std(0,ddof=0))
        assert np.array_equal(h['bias'],np.eye(4)[raw['fit390']['labels']].mean(0))
    result=evaluate(values,y)['metrics']['softmax']
    assert int(row['correct'])==int((values.argmax(1)==y).sum())
    for key in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']:
        assert float(row[key])==result[key]
    for cr in [r for r in pc if r['scope']==scope and r['condition']==condition]:
        c=CLASS_NAMES.index(cr['class_name'])
        assert json.loads(cr['confusion_row'])==result['confusion_matrix'][c]
        assert float(cr['Recall'])==result['recall'][c]
    recalc.append(dict(scope=scope,condition=condition,source_scores_exact=True,metrics_exact=True,normalizer_train_only=True))
save('independent_recalculation.json',dict(status='PASS',saved_head_forward_exact=True,normalizers_recomputed_from390=True,
    all_metrics_and_confusions_exact=True,source_hashes_unchanged=True,checks=recalc))

ca=predictions['calibration97'];y=ca['labels'];ids=ca['ids'].tolist()
bp=ca['original_mean_reference'].argmax(1);sp=ca['SCORE8_RIDGE'].argmax(1);cp=ca['FULL_CLS1536_RIDGE'].argmax(1)
evidence=rows(H.parent/'ei_calibration_error_repairability_20261118/全部97条证据与可修正性.csv')
assert [r['record_id'] for r in evidence]==ids
casebook=[]
for i,rid in enumerate(ids):
    if bp[i]!=y[i] or cp[i]!=bp[i] or sp[i]!=bp[i]:
        casebook.append(dict(record_id=rid,true_class=CLASS_NAMES[y[i]],K=int(raw['calibration97']['counts'][i]),
            original_mean=CLASS_NAMES[bp[i]],score_readout=CLASS_NAMES[sp[i]],full_CLS_readout=CLASS_NAMES[cp[i]],
            original_error_geometry=evidence[i]['repairability_bucket'],
            CLS_corrects_base=bool(cp[i]==y[i] and bp[i]!=y[i]),CLS_harms_base=bool(cp[i]!=y[i] and bp[i]==y[i]),
            CLS_only_correct_vs_SCORE=bool(cp[i]==y[i] and sp[i]!=y[i]),SCORE_only_correct_vs_CLS=bool(sp[i]==y[i] and cp[i]!=y[i])))
table('原错误与新增错误逐例对照.csv',casebook)
geometry=[]
for condition in ['original_mean_reference','SCORE8_RIDGE','FULL_CLS1536_RIDGE']:
    pred=ca[condition].argmax(1)
    for bucket in sorted(set(r['repairability_bucket'] for r in evidence)):
        mask=np.array([r['repairability_bucket']==bucket for r in evidence])
        geometry.append(dict(condition=condition,original_geometry=bucket,N=int(mask.sum()),correct=int((mask&(pred==y)).sum())))
table('原错误几何覆盖.csv',geometry)
cleanup=read(H/'bytecode_cleanup_completion_verified.json')
assert cleanup['exit_code']==0
clean=json.loads(cleanup['stdout']);resource=json.loads(read(H/'final_resource_status.json')['stdout'])
mt='|条件|正确数|纠错/新增错误|mAP%|mAUC%|Macro-F1%|mS2%|\n|---|---:|---:|---:|---:|---:|---:|\n'
for r in metrics:
    if r['scope']!='calibration97':continue
    mt+=f"|{r['condition']}|{r['correct']}/97|{r['corrections']}/{r['new_errors']}|{100*float(r['mAP']):.6f}|{100*float(r['mAUC']):.6f}|{100*float(r['F1']):.6f}|{100*float(r['mS2']):.6f}|\n"
ct='|条件|no_amd召回%|dry召回%|PCV召回%|wet召回%|\n|---|---:|---:|---:|---:|\n'
for condition in p['conditions']:
    q=[r for r in pc if r['scope']=='calibration97' and r['condition']==condition]
    ct+='|'+condition+'|'+'|'.join(f"{100*float(r['Recall']):.6f}" for r in q)+'|\n'
changed='\n'.join('- `'+r['record_id']+'`：真类'+r['true_class']+'；原均值'+r['original_mean']+'→完整CLS '+r['full_CLS_readout']+'；'+('纠正原错' if r['CLS_corrects_base'] else '新增错误')+'。' for r in casebook if r['CLS_corrects_base'] or r['CLS_harms_base'])
report=f'''# 完整CLS与原分数读出：390拟合、97校准固定对照

## Material Passport

日期：2026-11-18。状态：实际完成、独立复算通过、停止。类型：冻结原EI的读出可行性诊断。原EI只用390条训练，不含MSRA。97条不进入本次读出拟合，但已反复参与分析，患者独立性UNKNOWN。不是新的独立泛化或临床验证。

## 1. 问题、固定方案与区别

上一轮CLS先压到8维，方差只保留约45%，每折拟合仅2条dry，不能据此认定完整CLS信息无效。本轮不使用PCA，改为只用390条拟合，在相同97条上评价。与上轮同时改变了拟合池和压缩方式，因此不能将两轮分差直接归因取消PCA。

保持上轮同一种简单闭式岭读出：平方误差之和加系数1的权重平方惩罚，偏置不惩罚；390条等权、无重复采样。每维标准化仅使用390条；未看97条成绩选系数、头或终点。没有加入CE、类别权重、残差、门控或辅助损失。原研究中的原EI训练配置仍保持不变，闭式读出只是诊断工具。

两路原分类分数拼接为8维，对应36个监督参数；完整CFP/OCT均值CLS拼接为1536维，对应6148个监督参数。损失与正则系数相同，但参数量、有效容量和总正则效应不同。**不是严格等容量的新增信息因果检验。**

## 2. 先清理空间与真实特征来源

33346初次拒绝连接，用户确认开机后恢复。检查确认系统盘可用约27.8GiB，而数据盘仅约1.79GiB。pip缓存已空。只清理虚拟环境__pycache__中的2512个可再生成pyc文件，逻辑大小{clean['deleted_logical_bytes']/1024**2:.2f}MiB，实际磁盘释放{(clean['data_free_after']-clean['data_free_before'])/1024**2:.2f}MiB；没有删除安装源文件、数据、模型或历史日志。

一次过大的远程清理命令导致EOF，随后只读确认2512个缓存均仍存在、磁盘未变化，再改为短命令完成同一范围清理；该错误回执保留，不能把它算成已执行删除或成功实验。

本轮目录在系统盘`/root/{H.name}`，项目reproduction下仅新增指向它的目录链接。服务器最终新增文件共{resource['new_artifact_bytes']}字节，数据盘未用于保存新特征。最终系统盘可用{resource['system_free_bytes']/1024**3:.3f}GiB，数据盘可用{resource['data_free_bytes']/1024**3:.3f}GiB。

此前仅有97条缓存，390条不存在，故补做**一次冻结前向特征提取**：同一个新390训练EI检查点，CUDA BF16；固定第一阶段首张OCT及CFP/INT，每张第二阶段OCT单独产生postnorm CLS，再原均值汇聚，保留原头和原路由。本次390条涉及604张候选OCT。数据增强使用原eval预处理，未随机采样训练图像。

检查点SHA256：`{p['checkpoint_SHA256']}`。
390缓存SHA256：`{export['cache_SHA256']}`。
97缓存SHA256：`{p['calibration_cache_SHA256']}`。

源码与权重前后哈希、模型state前后哈希均一致；全部eval、requires_grad=False、原梯度None。首批原入口与受控入口逐值一致；固定CFP和INT的多图接口沿用已核验collect_bags；单OCT逐值恒等；分支分数和原路由复算最终均值logits逐值一致。390/97完整ID、标签、类别顺序和已知重复映射核验通过，未混入旧488特征。

## 3. 97条固定评价结果

{mt}
{ct}

完整CLS纠正5条、损害4条，净多对1条；PCV由11/22升至14/22，但dry由2/3降至1/3，wet由39/47降至38/47。分数读出纠正2条、损害1条，保护各类召回，但mAP由87.446706%降至83.467108%，因此同样未通过预先固定的完整保护条件。

两种读出互相比：完整CLS独有正确4条、分数独有正确4条，9条预测不同，其中1条两者均错而错类不同。它支持当前两套读出产生不同的病例判别取舍；不等于证明完整CLS已经提供可稳定泛化的额外信息。还存在6148对36的容量混杂。

两路分支分数已经经过原INT交换信息，不将它们称为彼此独立的纯单模态证据。

## 4. 9条完整CLS纠错/新增错误全部披露

{changed}

所有487条（390训练内和97校准）的得分、Softmax与预测均保存，逐类混淆矩阵和原20条错误覆盖另见CSV。真值只用于390拟合和97事后评价，没有按97标签选图、选病例、拟合规则或选择读出参数。

## 5. 训练表现与可支持的解释

390训练记录上，原均值390/390、完整CLS390/390、分数读出389/390；三者训练mAP均1。这些是训练内表现，不能用来证明可靠性或泛化。

完整CLS岭读出的有效特征自由度约{summary['fit_details'][1]['effective_feature_degrees_of_freedom']:.3f}，分数读出约{summary['fit_details'][0]['effective_feature_degrees_of_freedom']:.3f}（都不含偏置）。这表明“同一个岭系数”没有使容量等价，完整CLS接近对390条训练集的高自由度拟合，过拟合风险值得重视；但不据此宣布它是退化的唯一原因。

可能限制包括训练样本多样性、平方读出目标与分类排序目标不同、容量差异、特征学习和任务头对训练集的共同适配。当前结果不能分离这些解释，不能把下降直接归咎于dry样本少或CLS缺少病灶。

## 6. 决策与下一步边界

**NO-GO：不把本轮完整CLS头或分数头升级为新模块，不自动调参。** 原固定保护条件下两组均失败；不能用78/97单项提升抵消类别和mAP损失。

关于原始CLS是否完全缺少疾病信息，仍然**INCONCLUSIVE**。完整CLS有不同纠错，但未获得受保护的净优势，亦未排除容量混杂。当前最有依据的问题是：额外可变读出能够改变部分错误，同时仍损害原正确边界；还没有得到可靠的纠错选择依据。

本轮不批准继续加注意力、非线性头或残差。若继续研究，应先解决纠错拟合监督与评价证据：390上原模型零错误，不能提供实际基线错误的直接纠错覆盖；97虽有错误，但dry仅3条且已多次使用。不能将这97条反复试出的选择器再称为独立验证。先固定后续信息来源和保护目标，再讨论是否值得一组新的训练；不自动重建更多上游或读取Test。

## 7. 实际成本、核验与停止

冻结390特征提取实测{export['seconds']:.3f}秒，峰值GPU分配{export['peak_allocated_bytes']/1024**3:.3f}GiB，GPU为{export['GPU']}。这里包含加载与哈希等开销，不将其全部声称为满负荷GPU时间或编造租费。小头闭式拟合与评价CPU实测{summary['fit_seconds']:.3f}秒（不含Python库启动）。没有原模型训练、反向传播、优化器或原参数更新。

保存头重算全部训练/校准预测逐值一致；从390重算标准化及截距逐值一致；统一评价函数重算全部指标和混淆矩阵逐值一致。首次复算未限制BLAS线程，完整CLS矩阵乘法出现2.22e-16差异，已记录；复算线程与原拟合统一为1后逐值一致，未放宽标准或修改预测。另用sklearn Ridge核验闭式解，最大误差分数头{summary['fit_details'][0]['independent_solver_max_abs_delta']:.3g}、完整CLS头{summary['fit_details'][1]['independent_solver_max_abs_delta']:.3g}。没有为了复核追加候选配置。

未读取或运行122开发预测、图像或Test；划分文件只读，用其中ID做角色排除。所有历史源码、检查点、划分及预测保持不变。服务器最终GPU任务列表为空，不自动关机或启动下一项实验。
'''
write('完整CLS与分数读出审查报告.md',report)
save('execution_log.json',dict(status='COMPLETE_STOPPED',phases=['source and disk inspection','regenerable bytecode cleanup','single frozen390 export','two fixed closed-form readouts','independent saved-output verification'],
    original_model_updated=False,backward=False,optimizer=False,diagnostic_head_fitting=True,fit_records=390,evaluation_records=97,
    development122=False,Test=False,hyperparameter_search=False,
    input_files=list(source['input_SHA256']),extra_posthoc_group_source=str(H.parent/'ei_calibration_error_repairability_20261118/全部97条证据与可修正性.csv'),
    source_checkpoint_inputs_and_hashes='verified_download/export_completed.json',
    errors=['initial connection refusal before server restored','oversized cleanup command EOF; independently confirmed no deletion before short replacement command','initial saved-head comparison differed by 2.22e-16 due to BLAS threading; original one-thread path restored bitwise equality'],
    terminal_GPU_processes=resource['GPU_processes'],decisions=summary['decisions']))
lines=[]
for q in sorted(H.rglob('*')):
    if q.is_file() and q.name!='SHA256SUMS.txt':lines.append(f'{sha(q)}  {q.relative_to(H)}')
for q,digest in source['input_SHA256'].items():lines.append(f'{digest}  {q}')
extra=H.parent/'ei_calibration_error_repairability_20261118/全部97条证据与可修正性.csv'
lines.append(f'{sha(extra)}  {extra}')
write('SHA256SUMS.txt','\n'.join(lines)+'\n')
print(json.dumps(dict(status='COMPLETE_VERIFIED_STOPPED',report=str(H/'完整CLS与分数读出审查报告.md'),all_checks_passed=True),ensure_ascii=True))
