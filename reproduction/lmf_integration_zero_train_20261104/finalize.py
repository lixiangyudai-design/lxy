"""Independent local qualification of downloaded zero-update evidence."""
from pathlib import Path
import csv,datetime,hashlib,importlib.util,json
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];D=H/'verified_download'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
manifest=read(D/'remote_output_manifest.json');done=read(D/'completed.json')
assert done==manifest['completed'] and manifest['exit']=='0' and not manifest['failed_exists'] and not manifest['pid_proc_exists']
assert done['state']=='completed' and done['training_updates']==done['optimizer_instances']==0
for n,v in manifest['files'].items():
 p=D/n if (D/n).is_file() else H/n
 assert p.is_file() and sha(p)==v['sha256'],n
provenance=read(D/'feature_provenance.json');frozen=read(D/'frozen_state_check.json');grad=read(D/'gradient_receipt.json')
assert frozen['before']==frozen['after']==provenance['model_state_sha256']
assert all(frozen[k] for k in ['all_original_parameters_and_buffers_unchanged','all_original_gradients_None','all_original_modules_eval','head_states_unchanged'])
tr=arr(D/'paired_train_CLS.npz');va=arr(D/'paired_val_CLS.npz');bp=arr(D/'baseline_reproduction.npz')
class_order=['no_amd','dry_amd','pcv','wet_amd'];cm={s:i for i,s in enumerate(class_order)}
def official(name):
 return dict(line.rsplit('\t',1) for line in (ROOT/f'datasplit/{name}/anno.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip())
for z,name,n in [(tr,'mmc-amd_train_balance',610),(va,'mmc-amd_val',79)]:
 annotations=official(name);assert list(annotations)==z['ids'].tolist() and len(annotations)==n
 assert np.array_equal(z['labels'],[cm[annotations[rid]] for rid in z['ids']])
 assert np.array_equal(z['candidate_counts'],[len(rid.split(',')[1].split()) for rid in z['ids']])
 assert z['cfp'].shape==z['oct_mean'].shape==(n,768)
 assert np.isfinite(z['cfp']).all() and np.isfinite(z['oct_mean']).all()
assert not set(tr['ids'])&set(va['ids'])
assert Counter(tr['labels'])==Counter({0:155,1:19,2:144,3:292})
assert grad['all_train_not_val'] and set(grad['record_ids'])<=set(tr['ids'])
rows=list(csv.DictReader((D/'TRAIN_gradient_statistics.csv').open(encoding='utf-8-sig')))
assert len(rows)==32 and all(np.isfinite(float(r['gradient_norm'])) and float(r['gradient_norm'])>0 for r in rows)
assert {(r['head'],r['autocast_BF16'],r['batch']) for r in rows}=={(h,b,n) for h in ['LMF','MLP'] for b in ['True','False'] for n in ['1','8']}
ref=arr(H.parent/'nkm_ei_integration_resume_20261103/verified_download/initialization_outputs.npz')
assert all(np.array_equal(bp[k],ref[k]) for k in ['ids','labels','single','mean'])
assert np.array_equal(va['ids'],bp['ids']) and np.array_equal(va['labels'],bp['labels'])
spec=importlib.util.spec_from_file_location('metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
metrics=m.evaluate(bp['mean'],bp['labels'])['metrics']['softmax'];correct=int((bp['mean'].argmax(1)==bp['labels']).sum());assert correct==69
local_source=[]
for path,digest in read(H/'input_manifest.json').items():
 marker='/code/'
 if marker not in path:continue
 p=ROOT/path.split(marker,1)[1]
 if p.is_file():assert sha(p)==digest;local_source.append(str(p))
save('baseline_metrics_independently_recomputed.json',dict(correct=correct,metrics=metrics,scope='Existing EI mean baseline only; no new-head evaluation'))
reviews=[]
reviews.append(dict(stage=1,type='信源审核',passed=True,evidence='All downloaded hashes match server manifest. Local annotations independently match610/79 IDs, labels, candidate counts. Model/current adapter SHA pinned. Source-compatible local files unchanged.',limitation='Raw checkpoint retained on server; paired TRAIN features are task-fitted, not OOF; unknown patient identity.'))
reviews.append(dict(stage=2,type='逻辑审核',passed=True,evidence='79 single/mean arrays bitwise match prior authority. New heads receive CFP and OCT-mean CLS directly; original original heads/router remain baseline controls. TRAIN-only CE autograd used, 32 positive finite gradient entries, zero optimizer/update.',limitation='New random readout is not baseline-equivalent. Small gradient batch cannot establish learning effectiveness or convergence.'))
reviews.append(dict(stage=3,type='未证实信息审核',passed=True,evidence='No new-head validation metrics, no efficacy claim, no Test, no training/search/extension. FP32 parameters with BF16 autocast tested; no claim of native all-BF16 parameters or independent generalization.',limitation='Classification benefit and technical novelty unverified. Training protocol and matched LMF/MLP experiment require a separate authorized stage.'))
save('independent_review.json',dict(state='PASS_ZERO_UPDATE_INTERFACE_ONLY',ordered_serial_reviews=reviews,local_source_files_checked=local_source,completed_unix=done['completed_unix'],no_training=True))
t=datetime.datetime.fromtimestamp(done['completed_unix'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()
report=f'''## Material Passport
类型：零参数更新接口核验与训练特征准备。完成时间：{t}。
状态：服务器接口核验通过；分类有效性未验证；正式训练未启动。

# 结论
已补齐来源一致的610条正式训练记录CFP/OCT均值CLS，及79条开发验证记录成对CLS。LMF和相近参数MLP均通过服务器FP32及BF16自动混合精度的形状、有限性与TRAIN标签CE梯度检查。可以进入受控训练方案评审，但不据此认定模块有效或构成创新。

# 实际路径和数据来源
读取原EI best441及当前A_MSRA endpoint147适配器，保留INT、MSRA、第二阶段OCT均值与原分类头及路由。第一阶段仍使用排序首张OCT。仅补提每条训练记录的CFP CLS，OCT逐图CLS复用11月3日同模型缓存，没有再次遍历所有候选提取OCT。
本轮每条训练记录标准前向同时核对首张OCT CLS，610条全部与缓存逐值一致。OCT候选均值使用GPU FP32归约；验证集两路CLS与已有组件缓存逐值一致。单图及均值79条输出与权威数组逐值一致。

正式训练610条唯一记录，类别计数155/19/144/292；类别平衡采样1168行，不是1168个独立病例。训练、验证记录ID无重叠，患者级独立性UNKNOWN。缓存是已在当前训练集拟合的模型产生的任务内特征，不是OOF，也不能拿它拟合并宣称无偏的输出层融合权重。

# 接入语义
LMF输入为两路[B,768] post-norm CLS，OCT为同一记录全部候选均值，输出[B,4]新分类logits。它研究新的联合读出，不改变实例聚合。MLP接收拼接的[B,1536]特征。两路特征已受INT影响，不能称为相互独立的单模态证据。
新头CE直接监督自己的logits，绕开原融合分数detach对新头的阻断；原EI参数仍全部冻结。原分类头与路由仅作为原基线保留，不参与新头的预测。冻结原模型不意味着新头自动继承69/79能力，没有初始化等价性保证；本轮没有实现残差叠加或概率融合。

# 实测检查
|项目|结果|
|---|---|
|LMF rank4参数量|24,616|
|拼接MLP hidden16参数量|24,660，相差44|
|输入/输出|两路[B,768]到[B,4]；B=1、8|
|梯度|FP32、BF16 autocast下，TRAIN真实批次CE的所有参数梯度有限非零|
|原模型参数、缓冲、梯度|状态哈希前后相等；全部eval、原参数.grad均None|
|新头状态|参数哈希前后不变；autograd.grad不累积.grad|
|优化器/参数更新/Test|0/0/0|
|运行环境|{done['torch_version']}，{done['device']}|
|核心运行耗时|{done['elapsed_seconds']:.3f}秒；含特征准备及核验，不是训练耗时|
|峰值预留显存|{done['peak_reserved_bytes']/2**30:.3f} GiB|
|进程|PID {manifest['training_pid']}已退出，exit=0，failed.json不存在|

BF16项指FP32新头参数在autocast下测试，并非原生全BF16权重的数值等价性测试。没有安装依赖、下载权重、保存新模型权重或运行验证标签梯度。

# 基线独立复算
现有均值基线：mAP {metrics['mAP']*100:.8f}%，mAUC {metrics['mAUC']*100:.8f}%，mS2 {metrics['mS2']*100:.8f}%，正确{correct}/79。该数字不是LMF或MLP的新成绩。

# 下一步与停止条件
最低成本下一步是基于已冻结成对缓存的LMF与相近参数MLP同协议对照，只监督新头，不追加骨干训练、损失或新模块。rank4/hidden16仅为本次接口规格，不宣称经验证选优。正式预算、学习率与调度应先固定；不能直接把此前覆盖整个147步的预热期当作新随机分类头已经充分训练的证据，也不能因此自动增加预算。
应同时比较原均值基线、MLP和LMF的总体及逐类表现与全部纠错/新增错误；仅优于MLP但低于原基线不能称实用改善。若没有胜过参数/预算对照、牺牲dry或PCV、需要反复针对79例调参，则停止，不自动扩展。
当前只有接口通过，无分类收益、统计显著、患者独立泛化或原创性证据。完成本轮后停止；服务器保持开启。

# 审核
信源、逻辑、未证实信息由主智能体按顺序独立复核，见independent_review.json。逐参数梯度见verified_download/TRAIN_gradient_statistics.csv；输入SHA见input_hashes.json；成对特征及来源回执已保存于本目录及服务器同名任务目录。未启用子智能体。
'''
with (H/'LMF接入与特征准备零训练审计报告.md').open('x',encoding='utf-8') as f:f.write(report)
receipts=[json.loads(s) for s in (H/'ssh_receipts.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
save('execution_log.json',dict(scope='Zero-update frozen forward and TRAIN-only autograd.grad',server_exec_receipts=[r for r in receipts if r.get('op')=='exec'],optimizer_instances=0,updates=0,new_head_validation_metrics=False,download_count=13,stop='Completed interface only; no automatic training',checks_finished=t))
files=[p for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['SHA256SUMS.txt','ssh_receipts.jsonl']]
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(files):f.write(sha(p)+'  '+p.relative_to(H).as_posix()+'\n')
print(json.dumps(dict(state='PASS_INTERFACE_ONLY',completed=t,correct_baseline=correct,train_records=610,val_records=79,report=str(H/'LMF接入与特征准备零训练审计报告.md')),ensure_ascii=False))
