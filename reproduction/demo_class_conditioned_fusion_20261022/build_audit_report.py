"""Report the one completed run, including failed development thresholds."""
import csv,json,hashlib,math,tarfile
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent;D=P/'verified_download';ROOT=P.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):
    with (P/name).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'
def sid(s):return Path(s.split(',')[0]).stem
r=read(P/'independent_verification.json');cfg=read(P/'config.json');done=read(D/'run/completed.json');pre=read(D/'prepare/passed.json')
assert r['state']=='verified' and all(r['verification'].values()) and r['candidate'] is None
steps=cfg['validation_steps'];best=r['best_mAP']['iteration'];end=1470
diag=np.load(ROOT/'reproduction/demo_group_diagnostic_20261022/verified_download/diagnostic_arrays.npz',allow_pickle=False)
train=np.load(D/'prepare/original_train.npz',allow_pickle=False)
tc=int((train['scores'].argmax(1)==train['labels']).sum());tce=float(torch.nn.functional.cross_entropy(torch.from_numpy(train['scores']),torch.from_numpy(train['labels'])))
stats={}
for s in [best,441,end]:
    a=np.load(D/f'run/validation_step{s:04d}.npz',allow_pickle=False)
    eff=a['weights']*diag['gates'][:,None,:]
    stats[str(s)]={'additional_class_weight_means':a['weights'].mean(0).tolist(),'effective_expert_coefficient_means':eff.mean(0).tolist()}
known=((diag['labels']==1)|(diag['labels']==2))&(diag['scores'].argmax(1)==3)
failure={'outcome':'development_screen_failed','not_runtime_failure':True,'all_passing_steps':r['all_passing_steps'],
    'max_correct':max(round(v['accuracy']*79) for v in r['all_step_metrics'].values()),
    'max_dry_recall':max(v['recall'][1] for v in r['all_step_metrics'].values()),
    'max_PCV_recall':max(v['recall'][2] for v in r['all_step_metrics'].values()),
    'original_train_correct':tc,'original_train_n':len(train['labels']),'original_train_CE':tce,
    'original_train_class_correct_support':[[int(((train['scores'].argmax(1)==train['labels'])&(train['labels']==c)).sum()),int((train['labels']==c).sum())] for c in range(4)],
    'additional_gate_is_not_replacement_gate':True,'original_joint_gate_lt_one_third_count':int((diag['gates'][:,2]<1/3).sum()),
    'effective_expert_coefficients':stats,'unique_failure_cause':'not identified; no additional tuning or module started'}
save('failure_analysis.json',failure)
out=[]
def add(s):out.append(s.strip()+'\n')
add('# DeMo类别条件分组融合实验审计报告')
add('''## Material Passport

- Type：受控代码实验、冻结特征门控筛选。
- Status：EXECUTION VERIFIED；DEVELOPMENT SCREEN FAILED。
- Date：2026-10-22（北京时间）。
- Scope：一组固定配置，主智能体串行执行；没有子智能体、Test或后续自动训练。
- Conclusion：本轮实现与训练正常完成，但未产生符合用户预设标准的候选；保留EI＋MSRA参考并暂停。''')
add(f'''## 1. 结果先行

正式运行于{read(D/'run/started.json')['time']}启动，{done['time']}完成，共1470更新，exit=0。11个验证时点全部未通过预设门槛。最高Softmax mAP检查点为**147步**，59/79正确；全程最多62/79正确（441步），仍低于69/79。不能把mAP轻微改善称为达到基线或补救成功。没有合格候选检查点，也没有事后更改筛选规则。

最佳mAP、最高准确率时点和终点分别列示；441步只是完整结果中的准确率峰值，**不作为重新选出的最佳或合格候选**。''')
keys=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
models={'EI＋MSRA':r['controls']['EI_MSRA'],'原独立DeMo441':r['controls']['independent_DeMo441'],
        '类别条件门控147步（最高mAP）':r['all_step_metrics'][str(best)],
        '类别条件门控441步（准确率峰值，仅描述）':r['all_step_metrics']['441'],
        '类别条件门控1470步（终点）':r['all_step_metrics']['1470']}
add(table(['模型/时点','mAP','mAUC','mS2','Macro P','Macro R','Macro F1','Accuracy'],[[n]+[f'{m[k]*100:.4f}' for k in keys] for n,m in models.items()]))
add('全部指标为百分数。mAP/mAUC统一用Softmax概率，P/R/F1为宏平均，Accuracy为总体准确率；与旧raw-logits截图不可混比。')
add('## 2. 实际源码与调用关系审查')
add('''已核对 `bimodal_demo.py`、`residual_demo.py`、原筛选 `screen.py`、上轮干预源码与报告、当前441检查点、训练/验证缓存及 `single_label_metrics.py`。

实际调用：`BimodalDeMo.forward → hdm → atmoe → experts → values×原gates → flatten → bottleneck → classifier`。当前检查点 heads=1、dim=64，专家张量[B,3,64]按CFP、OCT、Joint排列；原门控[B,1,3]，乘法后的FP32特征flatten为[B,192]；随后是BN192与无偏置Linear192→4。此布局由源码及真实缓存输出核对，不是从报告反推。多头布局没有被假定为同样切片。

新调用：原加权融合F[B,192] → `Linear192→32 / GELU / Linear32→12` → [B,4,3] → 3×Softmax(group) → 每类分别缩放CFP64/OCT64/Joint64 → 原冻结BN → 原冻结分类器 → 取对应类别分数组成4维logits。门控输入只有特征，不含真实标签；四类权重同时计算，推理不需要真实类别。

本轮没有调用残差模块，不使用EI logits+alpha×delta_logits，不把固定仅Joint门控作为预测方案。EI＋MSRA及原DeMo骨干/专家均作为冻结缓存来源，没有可训练梯度路径；运行时只优化新增门控。新门控共**6572**参数。原门控、BN和分类器参数没有更新。

新增门控采用FP32计算；乘法特征与原neck保持FP32，原分类器保持CUDA BF16 autocast。对四个类别分别保留原B×192读出形状，避免把类别展开为B×4后引入GEMM形状差异。初始化末层为零，权重恰好全1。源码SHA见 `implementation_review.json` 和 `verified_download/prepare/source_manifest.json`。''')
add('## 3. 初始化、梯度及冻结检查')
add(table(['检查','实际结果'],[
    ['CPU合成输入形状','logits[B,4]；类别组权重[B,4,3]；数值有限；B=1也通过'],
    ['CPU初始logits','与原冻结读出逐值完全相同'],
    ['真实79例初始logits最大差',pre['initial_max_logit_difference']],
    ['真实79例初始Softmax最大差',pre['initial_max_probability_difference']],
    ['真实79例预测变化',pre['initial_prediction_changes']],
    ['初始类别权重','全部严格等于1'],
    ['新增梯度','末层首步非零有限；第一次更新后第一层也非零有限'],
    ['冻结项','所有检查点的BN参数/均值/方差/计数器与原DeMo逐项完全相同；原classifier完全相同'],
    ['验证期间状态','完整readout state哈希前后相同，BN持续eval'],
    ['预检状态','两步真实训练样本梯度检查状态已丢弃，正式阶段重新加载零末层初始化']]))
add('''首步第一层梯度为零来自零末层，符合链式求导；不能要求零末层初始化时第一层也立即非零。CPU及真实样本的第二次反向均证实梯度已传入第一层。真实样本末层weight/bias首步梯度范数为0.05328487/0.11139128；第二步第一层weight梯度范数约0.00011603。

预检、正式第0步都严格复现原独立DeMo79例logits，没有通过扩大误差标准掩盖初始化不等价。原始检查点、源码、缓存、数据划分与图像SHA前后不变。''')
add('## 4. 数据与预先固定训练协议')
add('''复用原缓存：610条唯一训练标注记录，类别数量[155,19,144,292]；原平衡训练列表1168行，每类292行。以平衡索引采样，重复行不会被当成新的独立样本。验证仍为79例，数量[20,20,20,19]。

训练和验证的成对ID、CFP单图路径、OCT单图路径均不相交；缓存每行SHA核对通过。另逐项核对原官方 `mmc-amd_train_balance/anno.txt`、`mmc-amd_val/anno.txt` 的ID与标签，均与缓存一致。没有读取Test文件或提取Test特征；没有把验证特征送入优化步骤。1470步的训练索引、标签和seed0平衡采样顺序均由本机独立重建核对。

原图像编码器无需重新运行；冻结DeMo441以eval模式将原token缓存转换为192维融合特征。训练与验证合计新融合缓存约0.53MB。该固定特征筛选没有随机图像增强，也不是原在线训练逐批次轨迹的重放。''')
add(table(['设置','固定值'],[
    ['优化器','SGD，momentum0.9，weight_decay0.0001，仅6572参数'],['学习率','0.01；前147步线性warmup；随后cosine至1e-6'],
    ['预算','1470更新；batch8；seed0；仅此一组'],['损失','新增类别条件logits的四类CrossEntropy'],
    ['验证','0到1470，每147步，共11次'],['最高mAP检查点','最大未舍入Softmax mAP，精确平局取较早时点'],
    ['合格候选','先满足全部预定阈值，再按Softmax mAP选择；没有通过则不保存候选'],
    ['其他类别保护','第5条保守落地：no_amd召回≥100%，wet召回≥14/19；另完整报告逐类AP/P/R/F1和新增错误']]))
add(f'''配置SHA256：`{sha(P/'config.json')}`。`config.json`、`formal_launch_review.json`均在正式运行前固定。预算是在已选DeMo441之后追加的一次门控适配1470更新，不能冒充与冷启动基线预算匹配的消融。''')
add('## 5. 全部验证时点及预设门槛判定')
rows=list(csv.DictReader((P/'validation_metrics.csv').open(encoding='utf-8-sig')))
add(table(['步数','mAP','mAUC','mS2','Macro P','Macro R','Macro F1','Accuracy','正确数','val CE','通过'],[[x['iteration']]+[f'{float(x[k])*100:.4f}' for k in keys]+[x['correct'],f'{float(x["validation_CE"]):.6f}',x['development_rules_passed']] for x in rows]))
bestm=r['all_step_metrics'][str(best)]
add(table(['规则','要求','最高mAP147步','所有时点情况'],[
    ['正确数','≥69/79','59/79','最大62/79，未达到'],['mS2','≥89.2649%',f'{bestm["mS2"]*100:.4f}%','所有时点均未达到'],
    ['dry召回','≥80%',f'{bestm["recall"][1]*100:.2f}%','最大65%，未达到'],['PCV召回','≥80%',f'{bestm["recall"][2]*100:.2f}%','最大60%，未达到'],
    ['明显类别退化检查','全部类别及新错误完整审查','no_amd100%、wet94.74%；dry/PCV明显低于基线','硬性前4条已失败，不接受候选']]))
add('''没有任何时点仅因新增的其他类别保护规则被淘汰：前四项本身就未通过。69/79等阈值只是开发筛查规则，不是统计显著性标准。

训练loss前147步均值0.112233，末147步均值0.065421，优化确实降低了训练损失。验证CE从第0步0.912997降至735步0.810304，再到终点0.820261；与此同时mAP在147步后总体降低，Accuracy则在441步达峰。它们度量的目标不同，不能将训练CE下降或概率排序变动等同为准确率提高。''')
add('## 6. 混淆矩阵、类别取舍及逐样本变化')
labels=['N','D','P','W']
for n,m in models.items():
    add('### '+n)
    add(table(['真值/预测','N','D','P','W'],[[labels[i]]+x for i,x in enumerate(m['confusion_matrix'])]))
    add('逐类召回N/D/P/W：'+'/'.join(f'{x*100:.2f}%' for x in m['recall'])+'。')
add('矩阵顺序N=no_amd、D=dry AMD、P=PCV、W=wet AMD。')
add(table(['时点','相对DeMo纠正/新增错','相对EI纠正/新增错','dry→wet','PCV→wet','18例重点纠正','仅概率变、类别不变'],[[x['iteration'],x['corrected_vs_DeMo']+'/'+x['new_errors_vs_DeMo'],x['corrected_vs_EI']+'/'+x['new_errors_vs_EI'],x['dry_to_wet'],x['PCV_to_wet'],x['focus18_corrected'],x['probability_only_changes_vs_DeMo']] for x in rows]))
add('''最高mAP147步仅纠正1例原DeMo错误，没有新增DeMo错误；相对EI纠正4例但损害12例EI原正确样本。dry→wet仍为8例，PCV→wet从10例降为9例。准确率峰值441步纠正4例DeMo错误、无新增错误；终点纠正5例同时新增2例错误。不能只报告纠正数。

完整869行（79×11）概率、预测、原DeMo/EI对照、12个类别组权重和纠错标志见 [per_sample_changes.csv](per_sample_changes.csv)。18例已知错误在全部11时点的198行明细见 [known18_all_steps.csv](known18_all_steps.csv)。逐类AP/AUC/P/R/F1见 [per_class_metrics.csv](per_class_metrics.csv)，全部混淆矩阵见 `confusion_matrices.json`。''')
cases=list(csv.DictReader((P/'per_sample_changes.csv').open(encoding='utf-8-sig')))
for s in [best,1470]:
    chosen=[x for x in cases if int(x['iteration'])==s and (x['corrected_vs_DeMo']=='True' or x['new_error_vs_DeMo']=='True')]
    add(f'### {s}步发生纠错或新增错误的样本')
    add(table(['ID','真值','原DeMo','EI','当前','相对DeMo'],[[sid(x['ID']),x['true'],x['original_DeMo_pred'],x['EI_pred'],x['pred'],'纠正' if x['corrected_vs_DeMo']=='True' else '新增错误'] for x in chosen]))
add('## 7. 为什么没有达到要求：事实与推测分开')
add('''### 已直接确认的事实

1. **没有发现初始化、冻结或梯度通路失效。** 初始输出严格一致，末层及后续第一层梯度正常，门控参数变化，原专家/BN/分类器不变。训练日志完整1470步，配置、输入和原结果未改变。
2. **学习到的改动不足以纠正多数验证错误。** 最高mAP点只有1例标签被纠正，另有75例仅概率变化；终点仍有7例dry→wet、9例PCV→wet。所有时点正确数、mS2、dry/PCV召回都未达门槛。
3. **原DeMo在训练与验证之间已有差距。** 原冻结DeMo在唯一训练缓存581/610正确（95.2459%），CE=0.135216；其中训练dry19/19正确，而验证dry10/20正确。新增门控只接受训练标签监督，不知道验证错误样本应如何改正。训练损失下降本身不能保证这些验证混淆减少。
4. **二次缩放不等于替换原专家门控。** 原融合块为F_g=g_g×E_g，新模块只得到F_g，所以实际专家系数是g_g×a_cg，a_cg∈(0,3)、每类三组a之和为3。前轮仅Joint干预是直接设专家系数[0,0,1]，两种操作不同。79例中68例的原Joint门控<1/3，即使a_joint趋近3，其Joint专家系数也仍小于1；当另两组趋近0时a_joint趋近3，通常也不能精确重现系数1。这个代数限制不依赖训练效果，但**不能单独证明它就是本次失败根因**。
5. 原BN和线性分类方向被冻结，本轮并未学习新表征或新分类方向；改变的是已有分组证据对不同类别的利用。该受限结构没有自动继承EI＋MSRA的原预测能力。

### 学到的类别权重及实际专家系数

下面均值在同79例上计算。类别权重是新增a，不是原DeMo的g；实际有效系数是逐样本先相乘再求均值，不能直接用两个均值相乘。''')
for s,st in stats.items():
    add(f'**{s}步**\n\n'+table(['类别','新增a CFP/OCT/Joint均值','实际g×a CFP/OCT/Joint均值'],[[c,'/'.join(f'{x:.5f}' for x in st['additional_class_weight_means'][i]),'/'.join(f'{x:.5f}' for x in st['effective_expert_coefficient_means'][i])] for i,c in enumerate(['no_amd','dry','PCV','wet'])]))
add('''### 合理解释，但尚未证实为唯一原因

- 训练样本上原有分类已经较好，CE监督倾向于继续拟合这些训练决策，而不一定学到验证集缺少的dry/PCV纠错规则；训练dry只有19条唯一记录，平衡采样只增加重复次数，不能增加病例多样性。
- 原门控已削弱的分组信息经过有限二次缩放，未必能达到上轮直接替换门控的有效证据组合；固定BN和分类方向也限制可调整空间。
- 后期训练CE继续下降而验证CE轻微回升、mAP下降，与进一步拟合训练分布相容；不能仅凭这条曲线声称已经唯一证明过拟合或确定唯一补救措施。

**证据不足：** 本轮没有学习率/优化器对照、新表示训练、不同数据队列或匹配预算独立重复，不能断言某个超参数、模型容量、类别条件思想或DeMo全部无效。准确结论是：**按本轮固定结构、起点、数据与预算，未能获得达到预设条件的候选。** 不追加训练或调参来追逐同79例。''')
add('## 8. 核验记录、检查点及保存位置')
add(table(['文件','用途','SHA256'],[[name,'最高mAP，仅诊断保留、未接受' if name=='best_mAP.pt' else '1470终点，未接受',x['sha256']] for name,x in r['checkpoints'].items()]))
add('''检查点保存的是6572参数门控与冻结原BN/分类器；完整原DeMo和EI＋MSRA继续引用原检查点，不重复覆盖。没有 `best_candidate.pt`，因为所有时点都未达门槛；不能将 `best_mAP.pt` 误称为合格模型。

成功源码在独立目录；实际运行输出、模型、验证NPZ、训练日志本机保留于 `verified_download/run/`，原始服务器目录为 `run/`。初始回执与合成测试也已保存。服务器和本机均保留数据，不删除旧实验。

独立复核 `verify_results_v2.py` 已重算11时点Softmax全部指标、869行逐样本记录、1470步索引/标签/LR调度，并逐项比较所有保存检查点的冻结BN/分类器。`verify_server.py`在服务器CPU读取检查点验证SHA及状态，实际训练Python已退出，exit0；核验时GPU计算列表为空。

本地首版审计对跨系统cosine学习率采用逐位浮点比较，在25行发现最大1.7347e-18差异；记录保留在 `postrun_audit_attempt1.json`。第二版仅将**独立LR算术比较**改为4×float64机器精度×0.01界限；初始化logits/概率仍严格零差，检查点状态仍逐项相等，没有重训、修改配置或改变任何历史结果。

本机：`C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016/reproduction/demo_class_conditioned_fusion_20261022`。

服务器：`/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/demo_class_conditioned_fusion_20261022`。''')
add('## 9. 结论、局限与停止状态')
add('''本轮**执行成功、开发筛选未通过**。保留所有结果、失败判定与证据；不替换当前EI＋MSRA参考，不启动另一种方案、不扩大预算或搜索参数。服务器保持开启。

79例验证集多轮用于开发，seed0受历史Test知情选择；本轮没有独立泛化、统计显著性或论文新颖性结论，也没有新Test结果。增加一次从已选DeMo检查点开始的1470更新预算需在后续论文中披露。

下一步状态：**暂停，等待用户后续明确指令。**''')
report=P/'DeMo类别条件分组融合实验审计报告.md';report.write_text('\n'.join(out),encoding='utf8')
# Serial main-agent source, logic, uncertainty reviews after result interpretation.
review=[]
review.append({'stage':1,'kind':'source','time':datetime.now().astimezone().isoformat(),'passed':True,
    'evidence':'Server input/cache/image SHA unchanged; official train/val IDs+labels match; CPU checkpoint read proves original BN/classifier equal; initialization exact; canonical probability metrics.'})
assert r['candidate'] is None and failure['max_correct']==62 and failure['max_dry_recall']==.65 and failure['max_PCV_recall']==.6
for row in rows:assert int(row['correct'])-58==int(row['corrected_vs_DeMo'])-int(row['new_errors_vs_DeMo'])
review.append({'stage':2,'kind':'logic','time':datetime.now().astimezone().isoformat(),'passed':True,
    'evidence':'All corrections/harms reconcile. HighestAP147 distinguished from highestaccuracy441 and endpoint1470. Every point fails original hard thresholds; no accepted checkpoint. Reweighting originalg*expert differs from replacingg.'})
review.append({'stage':3,'kind':'unknown','time':datetime.now().astimezone().isoformat(),'passed':True,
    'evidence':'No unique failure cause asserted; representation vs optimization vs train/val shift unresolved. Warmstart extra budget, repeatedval and seedselection disclosed. No Test/improvement/novelty/significance claims; stop rather than retune.'})
save('completion_review.json',{'state':'passed','time':datetime.now().astimezone().isoformat(),'executor':'current main agent serial; no subagents',
    'stages':review,'report_sha256':sha(report),'development_screen_passed':False,'no_followon_training':True,'server_kept_on':True})
# Bundle new local result analysis and all small verified artifacts; historical files not included.
files=[f for f in P.iterdir() if f.is_file() and f.suffix in ['.py','.json','.csv','.md']]+[f for f in D.rglob('*') if f.is_file()]
assert all(f.stat().st_size<4000000 for f in files)
manifest={str(f.relative_to(P)).replace('\\','/'):sha(f) for f in files}
save('analysis_delivery_manifest.json',manifest)
with tarfile.open(P/'analysis_delivery.tar.gz','x:gz') as t:
    for f in files+[P/'analysis_delivery_manifest.json']:t.add(f,arcname=f.relative_to(P))
print(json.dumps({'report':str(report),'report_sha256':sha(report),'archive_sha256':sha(P/'analysis_delivery.tar.gz'),
                  'archive_bytes':(P/'analysis_delivery.tar.gz').stat().st_size,'candidate':False},ensure_ascii=False))
