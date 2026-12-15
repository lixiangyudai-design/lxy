"""Pinned source/label audit only: no model imports, fits, gradients or Test."""
from pathlib import Path
from datetime import datetime
import ast,csv,hashlib,json,time
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent.parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def text(p):READS[str(p)]=sha(p);return Path(p).read_text(encoding='utf-8-sig')
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def robust(z):
 med=[]
 for i in range(len(z['ids'])):
  b=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(float);e=b-b.mean(1,keepdims=True);adjustment=np.median(e,axis=0)-e.mean(0);med.append(z['OCT_mean_logits'][i]+adjustment.astype(np.float32))
 s=np.stack([z['CFP_logits'],np.stack(med)],1)
 assert np.array_equal((s*z['route'][:,:,None]).sum(1),z['baseline_logits'])
 return s
def main():
 journal=R/'reproduction/journal_reliability_methods_review_20261105';sources=js(journal/'source_manifest.json');src={}
 for row in sources:
  if row['repo']=='INFORMSJoC/2023.0448':
   path=journal/'author_sources'/row['local'];assert sha(path)==row['sha256'];src[row['path']]=(path,text(path))
 mainpath,code=src['stage2/stage2.py'];upath,ucode=src['stage2/u.py'];tree=ast.parse(code);utree=ast.parse(ucode)
 # Static parsing only; no exec/import of the author's program or helpers.
 defs={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))};udefs={n.name:n for n in utree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 assert 'pred_correct' in defs and '(preds.argmax(-1) == labels).float()' in ast.get_source_segment(code,defs['pred_correct'])
 lines=[]
 needles=['train_X = data_i["dev"]','tgts = data_i["dev"]','train_X = torch.hstack','train_Y = pred_correct','train_X = train_X.sort','F.mse_loss(preds, pred_correct','def pred_correct','return (preds.argmax','self.net = MlpN','self.act = nn.Softplus','x = self.act(x)','self.fc = nn.Linear','return x','nn.Linear(min(length_logits','--nlayers','--n_nodes','_test_']
 for i,line in enumerate(code.splitlines(),1):
  if any(n in line for n in needles):lines.append(dict(path=str(mainpath),line=i,code=line.strip(),sha256=sha(mainpath)))
 for i,line in enumerate(ucode.splitlines(),1):
  if any(n in line for n in ['def relative_weighting','w = w / w.sum','def weighting','o = out * w','o = o.sum']):lines.append(dict(path=str(upath),line=i,code=line.strip(),sha256=sha(upath)))
 table('源码调用与行号.csv',lines)
 low=R/'reproduction/pdf_lowdim_confidence_calibration_20261105';protocol=js(low/'protocol.json');done=js(low/'completed.json');verification=js(low/'independent_verification.json');input_manifest=js(low/'input_manifest.json');split=js(low/'split_locked.json')
 assert done['state']=='completed' and verification['status']=='PASS'
 for key in ['train_baseline','val_baseline']:
  path=protocol['paths'][key];assert sha(path)==input_manifest[path]
 tr=ar(protocol['paths']['train_baseline']);va=ar(protocol['paths']['val_baseline']);saved=ar(low/'predictions_TRAIN_source_only.npz');fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices']);names=protocol['class_order']
 assert np.array_equal(saved['ids'],tr['ids']) and np.array_equal(saved['labels'],tr['labels']) and np.array_equal(saved['fit_indices'],fit) and np.array_equal(saved['holdout_indices'],hold)
 assert len(set(tr['ids']))==610 and not set(tr['ids'])&set(va['ids'])
 scores=robust(tr);assert np.array_equal(scores,saved['branch_scores']);vs=robust(va)
 pred=scores.argmax(2);yp=tr['labels'];correct=(pred==yp[:,None]).astype(np.int64)
 cases={(1,1):'both_correct',(1,0):'CFP_only_correct',(0,1):'OCT_only_correct',(0,0):'both_wrong'}
 label_rows=[]
 for i,rid in enumerate(tr['ids']):label_rows.append(dict(id=str(rid),true_class=names[yp[i]],probe_split='fit488' if i in set(fit) else 'internal_development122',CFP_prediction=names[pred[i,0]],OCT_robust_prediction=names[pred[i,1]],CFP_correctness_target=int(correct[i,0]),OCT_correctness_target=int(correct[i,1]),case=cases[tuple(correct[i])],source='task-fitted TRAIN cache; not OOF'))
 table('训练源610条正确性监督标签.csv',label_rows)
 coverage=[];summary={}
 for splitname,ids,labels,ss,g in [('train610',np.arange(610),yp,scores,tr['route']),('fit488',fit,yp,scores,tr['route']),('internal_development122',hold,yp,scores,tr['route']),('dev79_DESCRIPTION_ONLY',np.arange(79),va['labels'],vs,va['route'])]:
  pr=ss.argmax(2);good=(pr==labels[:,None]).astype(int);outcomes={name:int(((good[ids]==np.asarray(key)).all(1)).sum()) for key,name in cases.items()}
  summary[splitname]=dict(N=len(ids),cases=outcomes,total_binary_labels=len(ids)*2,correctness_positive=int(good[ids].sum()),correctness_negative=int((1-good[ids]).sum()),original_route_not_uniform_rows=int(np.any(g[ids]!=np.float32(.5),axis=1).sum()))
  for dimension in ['true_class','predicted_class']:
   for c,name in enumerate(names):
    for j,branch in enumerate(['CFP','OCT_ROBUST']):
     group=ids[labels[ids]==c] if dimension=='true_class' else ids[pr[ids,j]==c]
     coverage.append(dict(split=splitname,grouping=dimension,class_name=name,branch=branch,N=len(group),correctness_positive=int(good[group,j].sum()),correctness_negative=int((1-good[group,j]).sum()),source='description only, never training input' if splitname.startswith('dev79') else 'upstream task-fitted training records'))
 table('分支正确性监督覆盖.csv',coverage);save('supervision_summary.json',summary)
 # Exact input-collision check for the author's shared-regressor representations.
 collisions={}
 for name,ii in [('all_train',np.arange(610)),('fit488',fit)]:
  collisions[name]={}
  for view in ['raw_logits','sorted_logits']:
   x=scores[ii].reshape(-1,4);yy=correct[ii].reshape(-1);x=np.sort(x,axis=1) if view=='sorted_logits' else x
   mapping={}
   for xx,y in zip(x,yy):mapping.setdefault(tuple(xx.tolist()),set()).add(int(y))
   collisions[name][view]=dict(unique_inputs=len(mapping),identical_inputs_with_conflicting_targets=sum(len(z)>1 for z in mapping.values()),meaning='absence of exact collision does not establish generalization or useful separability')
 save('shared_input_collision_check.json',collisions)
 true_dry=[r for r in coverage if r['split']=='train610' and r['grouping']=='true_class' and r['class_name']=='dry_amd'];pred_dry=[r for r in coverage if r['split']=='train610' and r['grouping']=='predicted_class' and r['class_name']=='dry_amd']
 assert all(r['N']==19 and r['correctness_negative']==0 for r in true_dry)
 s610=summary['train610'];sf=summary['fit488'];sh=summary['internal_development122']
 report=f'''# Two-Stage Dynamic Fusion正确性监督审查

本轮只读固定作者代码、现有610训练源与79开发缓存，不导入作者程序，不创建模型、优化器或训练任务，不访问Test。作者源码固定提交12813913ef709962f5a955dbd73f1ab0a045e946，来源哈希及本地行号另表。下述“dev79”仅描述，不用于拟合或新方法选点。

## 1. 真正借鉴的是什么
作者stage2.py的pred_correct对每路logits取argmax，与真实标签比较，得到0或1。它监督“这一条记录的该分支是否判对”；不是把真实标签当作推理输入，也不是逐类可靠性标签，更不是直接给出最优融合比例。

上一组连续TCP目标是p(y_true)，即真实类别概率；新目标是1[argmax(s)=y]。两者不同：错误分支也可能给真类一定概率，正确分支概率也可能很低。0/1监督更直接对应正确性，但更离散、受稀少错误样本影响，不代表一定比TCP更容易泛化。上一组真实TCP在24条冲突记录上的事后排序可用，因此不能据本篇就认定TCP是失败根因。

## 2. 实际调用链和多个实现路径
- WModel：读取dev分数与标签，use_train为真时合并train；形成每路正确性标签，将模态与记录展平，共享一个回归器；输入四类分数先排序；可选择线性回归、SVR、随机森林等。排序后疾病类别身份被丢弃，保留的是分数形状。
- CModel/CNet/KNet：同样处理校准数据，神经回归路径直接接收模态×记录×类别分数。当前KNet调用Kannet，实际为MlpN，不是被注释的KAN。MlpN先Softplus输入，再经PReLU/Dropout和线性输出；没有末端Sigmoid。不能根据KNet名字推断网络。
- 神经路径的活动损失为预测可靠性与pred_correct之间的MSE，不是注释掉的分类CE或排序损失。
- relative_weighting直接以权重之和作归一化，然后乘原分支分数求和；两路使用同一组类别共享标量。作者张量主要为[M,N,C]，当前EI缓存为[N,M,C]，接入必须明确转置，不能只凭形状恰好相容。

## 3. 四类和参数是否被硬编码限制
四类分支分数可成为作者输入；Net输入层为min(length_logits,top_k_logits)，示例top_k=200不会要求实际必须200类。KNet的MlpN使用实际类别数，因此接口维度有适配空间，但未运行时核验。

作者不止一种模型。CLI默认Linear，n_layers默认0；README还演示KNet隐藏宽128、层数1。若仅把该演示的KNet输入改为4类，共享一个4→128→1读出时，静态算术为4×128+128+1(PReLU)+128+1=770参数。这是源码推导例子，不是本轮实际实例化统计，也不是选定新配置。此前8参数头可以单独研究0/1监督，不能冒称已复现原KNet。

## 4. 当前监督是否有内容
610唯一记录的两路正确性标签共{s610['total_binary_labels']}个，其中正例{s610['correctness_positive']}、负例{s610['correctness_negative']}。记录级情况为：两路均正确{s610['cases']['both_correct']}，仅CFP正确{s610['cases']['CFP_only_correct']}，仅OCT正确{s610['cases']['OCT_only_correct']}，两路均错{s610['cases']['both_wrong']}。

488拟合记录有{sf['correctness_negative']}个错误分支标签，122内部开发记录有{sh['correctness_negative']}个，因此不是没有任何正确性监督。监督覆盖应同时按真类和分支预测类别披露；真类dry在610中仍仅19条且两路都正确。另按“预测为dry”的组可能存在其他真类误判，详见覆盖CSV；不能把两种分组混淆为同一种缺失。

## 5. 原实现不能直接照搬的四个原因
1. 数据：WModel/CModel用dev拟合，可属于作者拥有独立后续评价集的设计；不能在本项目中直接用79例标签拟合，再以同一79例报告提升。作者主入口会加载其自己的train/val/test缓存；本轮没有执行。未来必须用独立脚本排除该入口。
2. 数值：普通线性/神经回归输出不被限制在[0,1]，归一化函数也没有分母保护。不能假定所有预测权重非负或和为正。两路实际都错时，监督理想标签为[0,0]；直接归一化理想标签会出现0/0。这是公式边界，不是本轮测到原作者运行出错，更不等于训练后必然为0。
3. 基线：即使两路初始预测都为0.5，直接归一化也得到等权，而非现有EI原路由。当前79条原路由均不等于[0.5,0.5]；不能默认作者头随机初始化保留原预测。若借鉴目标，需要保留已经通过的中性校准接口并独立检查，而不是直接替换路由。
4. 范围：两个正确性概率不是最优融合权重。两路均错没有正监督指向哪一路；两路对同一竞争类均为负边界时，非负类共享混合不能纠正。两路已交换INT信息，不能把它们当作独立证据直接继承其他框架的保证。

## 6. 结论及最小可证伪下一步（未执行）
**SOURCE_TARGET_VERIFIED；ORIGINAL_ENTRYPOINT_NOT_APPROVED；GO_FOR_ONE_OBJECTIVE_CONTROL_DESIGN_ONLY。** 可借鉴的是正确性监督，不是自动认可整个作者融合实现。

若用户批准下一步，最有信息价值的是保持上一组8参数输入、最大概率先验、中性初始化、同一488/122划分、MSE、优化器和200更新不变，仅将TCP目标改为0/1正确性。这样可以检查监督目标变化，而不是同时加大网络、换损失与换融合。它是针对EI的单因素监督对照，不是原TMF完整复现；不在本轮启动。

评价必须改清楚：对0/1正确性用二元Brier/MSE、正确性AUROC与分支选择；不能把它的0/1 MSE与上一组TCP MSE当作同一指标比较。应对最大Softmax、旧CLS头、旧8参数TCP头重新用同一0/1标签计算参照，保留18/24这一分支选择参照。只有一路正确的24条上要求严格超过简单参照，并完整披露改对/改错；初始化必须原路由和logits逐值相等。

122条已经用于本轮设计，只能作为开发对照。上游训练见过全部610、患者独立性UNKNOWN、dry无真类错误负例等限制不因换目标消失。任何结果都不能作为独立泛化证明。若结果仅Brier改善、选择仍不超过18/24，不进入正式融合；不延长预算、增加种子或搜索网络。若通过，也仅提出下一阶段设计，不自动评价79例或开GPU训练。

当前正式分类基线继续保留70/79。本轮没有任何新分类效果结果，也没有证明第3模块已经有效。
'''
 # Assert the specific route statement against actual data rather than report lore.
 assert summary['dev79_DESCRIPTION_ONLY']['original_route_not_uniform_rows']==79
 with (H/'正确性监督源码与EI适配审计报告.md').open('x',encoding='utf-8') as f:f.write(report)
 save('completion_and_serial_review.json',dict(source='PASS pinned code SHA, AST-only definitions and baseline caches verified',logic='PASS correctness probability separated from optimal weight; true/predicted disease grouping, axes, and target-specific metrics distinguished',unsupported_claims='PASS no author data-leakage accusation, observed divide-by-zero claim, runtime compatibility or efficacy claim',decision='GO_FOR_OBJECTIVE_CONTROL_DESIGN_ONLY',train=0,model_forward=0,optimizer=0,Test=False,GPU=False))
 assert all(sha(p)==h for p,h in READS.items())
 save('execution_log.json',dict(time=datetime.now().astimezone().isoformat(),seconds=time.monotonic()-START,files=READS,source_AST_parsed_only=True,author_module_imports=0,model_forward=0,training=0,gradient=0,optimizer=0,Test=False,GPU=False,inputs_unchanged=True,next='STOP_NO_AUTOMATIC_TRAINING'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.iterdir()):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
  for x,s in READS.items():f.write(s+'  '+x+'\n')
 print(json.dumps(dict(state='AUDIT_COMPLETE',summary=summary,predicted_dry_coverage=pred_dry,collision_check=collisions,report=str(H/'正确性监督源码与EI适配审计报告.md')),ensure_ascii=True))
if __name__=='__main__':main()
