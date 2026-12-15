"""Existing artifact aggregation only; no new forward, gradient or training."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json,time,importlib.util,csv
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent;START=time.monotonic();READ={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p,w=None):
 h=sha(p)
 if w is not None:assert h==w,str(p)
 READ[str(p)]=h;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8'))
def write(n,s):
 with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def js(n,x):write(n,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def out(n,df):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:df.to_csv(f,index=False)
def pins(folder,name):
 p=track(folder/name);d={}
 for line in p.read_text(encoding='utf-8').splitlines():
  hh,n=line.split('  ',1);path=Path(n);d[str(path if path.is_absolute() else folder/path)]=hh
 return d
def line(path,text):
 a=Path(path).read_text(encoding='utf-8').splitlines();return next(i for i,v in enumerate(a,1) if text in v)
def main():
 read(H/'scope.json');track(H/'build_dossier.py')
 control=R/'ei_dsmil_controlled_readout_run_20261109';factor=R/'ei_dsmil_factor_controls_20261109';prev=R/'ei_max_readout_ranking_control_20261109_env_fixed';current=R/'ei_max_readout_smoothap_control_20261109';countdir=R/'ei_patch_response_distribution_audit_20261109'
 pc=pins(control,'RESULT_SHA256SUMS.txt');pf=pins(factor,'RESULT_SHA256SUMS.txt');pk=pins(countdir,'SHA256SUMS.txt');mp=read(prev/'verified_download/download_manifest.json');mc=read(current/'verified_download/download_manifest.json')
 metric=current/'single_label_metrics.py';track(metric,'8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37');spec=importlib.util.spec_from_file_location('unified_metrics',metric);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 def path(source,name):
  folder={'control':control,'factor':factor,'prev':prev,'current':current}[source];p=folder/'verified_download'/name
  expected=pc[str(p)] if source=='control' else pf[str(p)] if source=='factor' else mp[name]['sha256'] if source=='prev' else mc[name]['sha256'];return track(p,expected)
 experiments=[('BASE','current','BASE_internal.npz',0,None,None,'Frozen EI+MSRA+OCTmean+centeredmedian','Base'),('CLS_MLP','control','CLS_step0200.npz',261088,8,200,'IdenticalMLP source control with PATCH_MEAN_MLP','SourcePair'),('PATCH_MEAN_MLP','factor','PATCH_MEAN_step0200.npz',261088,8,200,'IdenticalMLP source control with CLS_MLP; representation/scale both change','SourcePair'),('DSMIL_FULL','control','FULL_step0200.npz',260624,8,200,'Critical-instance-conditioned bag attention plus max stream','AggregationContext'),('GLOBAL_QUERY','control','MEAN_QUERY_step0200.npz',260624,8,200,'Global mean query bag attention plus max stream','AggregationContext'),('UNIFORM_DUAL','factor','UNIFORM_step0200.npz',30736,8,200,'Uniform bag plus max stream; registered260624 but active30736','AggregationContext'),('MAX_CE8','prev','CE_step0200.npz',6152,8,200,'Pure max actual full output; original independently trained max branch exact','CurrentModule'),('MAX_PAIR8','prev','CE_RANK_step0200.npz',6152,8,200,'Same max, only pairwise ranking objective added','ObjectivePair8'),('MAX_CE32','current','CE32_step0050.npz',6152,32,50,'Current research version, no AP added','ObjectivePair32'),('MAX_SAP32','current','CE_SAP32_step0050.npz',6152,32,50,'Same max and merged schedule, only OVR AP target added','ObjectivePair32')]
 ids=y=None;Z={};rows=[];classrows=[];source=[];samples=[]
 for name,src,filename,params,batch,steps,note,group in experiments:
  p=path(src,filename)
  with np.load(p,allow_pickle=False) as z:
   if ids is None:ids=z['ids'].copy();y=z['labels'].copy()
   else:assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['labels'])
   zz=z['logits'].copy()
  assert zz.shape==(122,4) and np.isfinite(zz).all();Z[name]=zz;r=m.evaluate(zz,y)['metrics']['softmax'];pred=zz.argmax(1);base=Z['BASE'].argmax(1)
  rows.append(dict(condition=name,N=122,correct=int((pred==y).sum()),**{k:100*r[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},active_parameters=params,batch_size=batch,updates=steps,presentations=None if batch is None else batch*steps,comparison_group=group,fixed_vs_base=int(((base!=y)&(pred==y)).sum()),new_vs_base=int(((base==y)&(pred!=y)).sum()),qualification=note))
  for c,cl in enumerate(m.CLASS_NAMES):classrows.append(dict(condition=name,Class=cl,support=int((y==c).sum()),correct=int(((y==c)&(pred==y)).sum()),Precision=100*r['class_precision'][c],Recall=100*r['recall'][c],F1=100*r['class_F1'][c],AP=100*r['class_AP'][c],AUC=100*r['class_AUC'][c],confusion_row=json.dumps(r['confusion_matrix'][c])))
  source.append(dict(condition=name,path=str(p),sha256=sha(p),shape=str(zz.shape),dtype=str(zz.dtype),split='Same122 internal development, not complete pipeline OOF',parameter_count=params,batch_size=batch,updates=steps,qualification=note))
  proba=np.exp(zz.astype(float)-zz.max(1,keepdims=True));proba/=proba.sum(1,keepdims=True)
  for i,rid in enumerate(ids):samples.append(dict(condition=name,id=str(rid),label=int(y[i]),prediction=int(pred[i]),correct=bool(pred[i]==y[i]),**{f'prob_{m.CLASS_NAMES[c]}':float(proba[i,c]) for c in range(4)}))
 df=pd.DataFrame(rows);classes=pd.DataFrame(classrows);sampledf=pd.DataFrame(samples);assert df.set_index('condition').loc['MAX_CE32','correct']==117
 out('现有实验与结论矩阵.csv',df);out('逐类指标.csv',classes);out('逐样本历史预测核对.csv',sampledf);out('预测来源清单.csv',pd.DataFrame(source))
 # Candidate-count linkage from an already verified metadata artifact, no image scan.
 p=countdir/'record_groups.csv';track(p,pk[str(p)]);counts=pd.read_csv(p);assert counts['id'].tolist()==ids.tolist() and np.array_equal(counts['label'],y)
 base=Z['BASE'].argmax(1);new=Z['MAX_CE32'].argmax(1);rec=pd.DataFrame(dict(id=ids,label=y,class_name=[m.CLASS_NAMES[c] for c in y],oct_count=counts['oct_count'],baseline_prediction=base,module3_prediction=new,baseline_correct=base==y,module3_correct=new==y,fixed=(base!=y)&(new==y),new_error=(base==y)&(new!=y)));rec['OCT_group']=np.where(rec['oct_count']>1,'multi','single')
 out('第三模块逐样本与OCT数量证据.csv',rec);groups=[]
 for key,g in rec.groupby('OCT_group',sort=False):groups.append(dict(group=key,N=len(g),baseline_correct=int(g['baseline_correct'].sum()),module3_correct=int(g['module3_correct'].sum()),fixes=int(g['fixed'].sum()),new_errors=int(g['new_error'].sum())))
 out('单多OCT分组证据.csv',pd.DataFrame(groups));assert rec['fixed'].sum()==7 and rec['new_error'].sum()==0 and rec.loc[rec['OCT_group']=='single','fixed'].sum()==5
 # Current actual module checkpoint, shape, exact parameter count and state provenance.
 cp=path('current','CE32_checkpoint0050.pt');b=torch.load(cp,map_location='cpu',weights_only=True);sd=b['state_dict'];assert len(sd)==4 and sum(v.numel() for v in sd.values())==6152 and b['step']==50
 assert all(tuple(sd[f'branches.{i}.weight'].shape)==(4,768) and tuple(sd[f'branches.{i}.bias'].shape)==(4,) for i in range(2)) and all(torch.isfinite(v).all() for v in sd.values())
 # Static source is checked against the actual historical frozen-export manifest.
 exported=R/'ei_dsmil_patch_interface_20261108';remote=read(exported/'input_manifest.json');payload=read(exported/'payload_SHA256.json');source_rows=[]
 for rel,needle,purpose in [('nets/ei_fusion.py','x = x[:, 0]','Original second-stage CLS classification'),('nets/ei_fusion.py','route_feature = route_feature.detach()','Frozen feature input to native route'),('nets/ei_fusion.py','out_scores = out_scores.detach()','Original fused score gradient boundary'),('reproduction/smsa_patch_adapter.py','class','Actual MSRA source, same historical hash')]:
  p=ROOT/rel;expected=remote['/root/autodl-tmp/ei_reproduction_20261017/code/'+rel];track(p,expected);source_rows.append(dict(path=str(p),sha256=sha(p),historical_hash_match=True,line=line(p,needle),purpose=purpose))
 for name,needle,purpose in [('export_and_probe.py','tokens[:,5:1029]','Postnorm1030tokens: CLS+4register+1024Patch+INT, only spatial token slice exported'),('cache_engine.py','base,cls,pr=frozen_forward','Frozen native INT/MSRA forward used for cache'),('cache_engine.py',"out['median']=",'Secondmodule remains in baseline score'),('median_readout.py','adjustment=median-e.mean(dim=0)','Centered median correction across OCT images')]:
  p=exported/name;track(p,payload[name]);source_rows.append(dict(path=str(p),sha256=sha(p),historical_hash_match=True,line=line(p,needle),purpose=purpose))
 for name,needle,purpose in [('max_readout.py','self.branches=','6152 trainable per-modality affine Patch readouts'),('max_readout.py','max(0).values','Per-class score max within each image'),('max_readout.py','torch.stack([self.branches[1]','Mean across OCT image score vectors'),('max_readout.py',"return batch['baseline_logits']",'Additive output correction; baseline not replaced'),('train_ap_once.py','for ARM in','CE32 and AP control training source')]:
  p=current/name;track(p,read(current/'payload_SHA256.json')[name]);source_rows.append(dict(path=str(p),sha256=sha(p),historical_hash_match=True,line=line(p,needle),purpose=purpose))
 out('源码调用链与SHA256.csv',pd.DataFrame(source_rows))
 overlaps=[
 dict(method='MaxMIL / DSMIL instance stream',known_core='Linear class scoring followed by class-wise maximum',current_same='Same core score aggregation principle',current_difference='Two INT-conditioned modality branches; per-image OCT max then image mean; native frozen EI route and additive frozen-base correction',novelty_status='Task/framework adaptation; cannot claim invention of max pooling or max instance readout',source='https://pmc.ncbi.nlm.nih.gov/articles/PMC8765709/'),
 dict(method='Full DSMIL',known_core='Max instance stream plus critical-instance-conditioned learned attention bag stream',current_same='Retains the instance score max component',current_difference='Removes bag attention/query stream and whole model replacement; adds only6152 parameters to frozen EI path',novelty_status='Simplification and integration, not new attention or wholly new DSMIL',source='https://github.com/binli123/dsmil-wsi/blob/80465ed534ac49b5e550833da56c27936f0b9440/dsmil.py'),
 dict(method='CAM',known_core='Classifier-weighted spatial class responses associated with a GAP classification network',current_same='Uses learned linear class scoring of spatially indexed representations',current_difference='Contextual Transformer tokens, score maximum and additive readout; no localization annotations or localization evaluation',novelty_status='A response map is not proof of lesion localization or a novel concept',source='https://arxiv.org/abs/1512.04150'),
 dict(method='OCT image mean/centered median module2',known_core='Readout across candidate OCT image-level CLS/head scores',current_same='Uses same upstream model and native modality route',current_difference='Module3 reads Patch responses within each image; does not replace image mean or median; new output adds to already-corrected z0',novelty_status='Distinct processing granularity; single-image fixes support non-identity to just more OCT views',source=str(exported/'median_readout.py')),
 dict(method='Feature-channel max then classifier',known_core='W(max_patch H)+b',current_same='Both involve a maximum operation',current_difference='Current computes max_patch(W H+b), generally different; no feature-channel max implemented',novelty_status='Technical distinction only; current score max remains established MIL',source=str(current/'max_readout.py'))]
 out('技术差异与已有方法.csv',pd.DataFrame(overlaps))
 evidence=[
 dict(claim='Original EI explicit final classification reads CLS',status='SOURCE_CONFIRMED',evidence='nets/ei_fusion.py x[:,0], original Patch affects CLS implicitly',limit='Cannot claim EI never uses Patch'),
 dict(claim='Module3 preserves first two modules and adds independent readout',status='SOURCE_CONFIRMED',evidence='z0 remains frozen EI+MSRA+mean+centeredmedian; route detached; output z0+delta',limit='No guarantee old correct predictions always preserved'),
 dict(claim='Current module gives seven corrections without new errors',status='OBSERVED_INTERNAL_ONLY',evidence='BASE110 vs MAX_CE32_50 117 on identical122; all7wet',limit='Upstream exposed610, repeated122, one seed; no independent generalization'),
 dict(claim='Benefit is entirely from seeing additional OCT images',status='NOT_SUPPORTED_AS_SOLE_EXPLANATION',evidence='5fixes among67single-OCT records; 2fixes among55multi-OCT',limit='Does not alone isolate Patch info from extra fitted linear capacity'),
 dict(claim='Patch source differs from CLS readout',status='PARTIAL_MATCHED_EVIDENCE',evidence='Same261088 MLP: CLS111 to Patchmean113,4fix2new; PCVtradeoff',limit='Not same6152 head as final max; source scale and optimization conditioning also change'),
 dict(claim='Critical-instance-conditioned attention is necessary',status='NOT_SUPPORTED_THIS_SCREEN',evidence='FULL113,globalquery114,uniformdual115; max-only116/117',limit='Active capacity/branch composition differs; no universal attention failure'),
 dict(claim='Current module removes all critical Patch selection',status='INCORRECT_WORDING',evidence='Class-wise max still selects largest response; only conditioned bag attention removed',limit='Must not erase the inherited MaxMIL mechanism'),
 dict(claim='Final max benefit exceeds a matched CLS classifier and matched Patchmean linear',status='NOT_AVAILABLE',evidence='Exact6152 CLS-linear/Patchmean-linear controls not completed',limit='Highest-priority missing module attribution test'),
 dict(claim='Current method has established lesion localization or class reliability',status='NOT_PROVEN',evidence='Only weak bag labels and model response maps; no clinical location target',limit='Post-Transformer Patch tokens have global context; no pure local lesion proof'),
 dict(claim='AP or pairwise losses explain current117 and ranking improvement',status='NOT_SUPPORTED',evidence='Current strongest observation from ordinaryCE32; pairwise/AP controls did not improve ranking',limit='Batch/update/gradient aggregation changes between CE8 andCE32 confounded'),
 dict(claim='Original independent innovation already established',status='NOT_ESTABLISHED',evidence='Linear+max is established; present differences are integration choices',limit='Need task-method rationale, matched controls, stable and independent evaluation; renaming is insufficient')]
 out('主张与验证证据.csv',pd.DataFrame(evidence))
 table='\n'.join(f"| {r.condition} | {int(r.correct)}/122 | {r.mAP:.4f} | {r.mAUC:.4f} | {r.F1:.4f} | {int(r.active_parameters)} | {str(r.batch_size)} × {str(r.updates)} |" for _,r in df.iterrows())
 gt='\n'.join(f"| {r['group']} | {r['N']} | {r['baseline_correct']} | {r['module3_correct']} | {r['fixes']} | {r['new_errors']} |" for r in groups)
 currentrow=df.set_index('condition').loc['MAX_CE32'];baserow=df.set_index('condition').loc['BASE'];delta={k:float(currentrow[k]-baserow[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}
 report=f'''# 第三模块：作用解释、技术差异与验证证据

## Material Passport

对象：现有第三模块候选，描述性名称“局部类别响应补充读出”；状态：源码与既有证据归纳完成；本轮仅静态审查、既有数组复算和小范围文献核查，不训练、不前向、不访问79例或Test。

## 1. 当前究竟是什么

第一模块MSRA保持；第二模块保留OCT逐图CLS均值与中心化中位数分数修正。第三模块在第二阶段最后归一化之后，从两模态各图像的1,024个768维Patch表征中，学习四类响应并逐类取最大值；OCT各图像的四维输出再等权平均，经冻结原路由融合后加到原z0。

建议工作名称是“局部类别响应补充读出”，仅作功能描述，不把新名字当新颖性证据。它确实是第三个工程模块候选；CE32是其训练配置，排序/AP损失是训练对照，不是第四模块。

必须更正：第三模块仍做类别最大响应选择。被移除的是DSMIL的“关键实例条件化的注意力bag聚合流”，不是全部类别关键Patch选择。不能把最大值分支写成不进行关键响应选择，也不能将其现有核心机制说成全新发明。

## 2. 解决什么问题，问题证据到哪里

原EI最终分类头显式读取CLS，Patch已通过Transformer和INT间接影响CLS，不能说原模型完全没有使用Patch。当前问题表述应是：在冻结已有全局决策的条件下，是否还能通过直接读出保留空间索引的Patch类别响应，补充可利用的判别信号。

已有对照表明这种补充在内部开发记录上有效，但尚未排除“额外分类参数”和训练协议的贡献。不能把动机直接写为病灶必然被背景淹没、PCV误判根因是尺度错位，或最大响应已定位真实病灶。Patch经过自注意力后含全局上下文，“局部”指其空间索引，不表示只有局部感受野。

## 3. 真实流程与公式

记图像m,k的Patch表征为H_mk∈R^(1024×768)，新增每模态一个W_m∈R^(4×768)、b_m∈R^4：

E_mk,i,c=W_m,c·H_mk,i+b_m,c；d_mk,c=max_i E_mk,i,c。

d_F=d_F1；d_O=(1/K)Σ_k d_Ok；delta=w_F d_F+w_O d_O；z=z0+delta；p=softmax(z)。

其中z0已包含原EI、MSRA、多OCT均值及第二模块的中位数修正，不能再重复加一次第二模块。w_F,w_O是原模型共享四类的两个模态路由权重，冻结复用；本模块没有类别级模态可靠性门控。输入分支已经经过INT，不能当作相互独立的纯单模态证据。

新增参数2×(768×4+4)=6,152，CPU读取当前CE32检查点的4个有限张量复核一致。两路W、b零初始化，初始delta=0，逐值保留z0；此性质只保证初始化，不保证训练后不引入新错。原参数不变也不等于原预测永远不变。

这里是“先逐Patch分类，再按类别取最大分数”，不是“先逐特征通道取最大值，再分类”。两者一般不等价，例如两Patch为(1,0)、(0,1)，权重(1,1)时，前者得1、后者得2。四类最大值还可以来自不同Patch，不能据此说定位了同一个病灶。

## 4. 与第二模块和现有方法的区别

第二模块处理同记录不同OCT图像之间的CLS/分类分数统计；第三模块处理每张图像内部Patch的类别分数，两者粒度不同。第三模块没有替换第二模块、原分类头或原路由，而是并行增加两路小型线性Patch分类映射，最终进行分数补充。

[DSMIL原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8765709/)与[固定作者代码](https://github.com/binli123/dsmil-wsi/blob/80465ed534ac49b5e550833da56c27936f0b9440/dsmil.py)显示，其实例流也是线性类别分数及最大值，另有关键实例引导的注意力流。因此当前core max是既有MIL机制。差异在于保留冻结EI决策、复用跨模态路由、按图像/模态两级处理并零初始化补充分数，是当前框架适配设计，不足以单独证明原创机制。

[CAM原文](https://arxiv.org/abs/1512.04150)及[作者项目](https://github.com/zhoubolei/CAM)说明空间类别响应和分类权重也不是新的概念。当前不是CAM定位系统，不能借其结果声称眼底病灶定位。2025实例MIL基准文章的全文服务在本轮访问失败，不以未打开全文或未审代码补作新颖性证据；见来源核查记录。本次为针对性重叠检查，不是穷尽的新颖性证明。

## 5. 已有实验：全部同一122例，协议差异不隐藏

| 条件 | 正确数 | mAP% | mAUC% | MacroF1% | 活动参数 | 批量×更新 |
|---|---:|---:|---:|---:|---:|---|
{table}

每个端点均从已保存NPZ按统一Softmax口径独立复算，ID和标签逐项一致。表中两个MLP来源对照为261,088参数，不是最终6,152参数；FULL/UNIFORM有效容量不同，不能把整张表看成全部参数完全匹配。CE8与CE32保留相同1,600次样本呈现，但更新次数/梯度归约等不同，不能把其改善只归因于批量或读出结构。

当前MAX_CE32相对冻结两模块基线：mAP{delta['mAP']:+.6f}、mAUC{delta['mAUC']:+.6f}、mS2{delta['mS2']:+.6f}、MacroF1{delta['F1']:+.6f}、Accuracy{delta['accuracy']:+.6f}个百分点；纠正7例wet，新增错误0。noAMD31/31、dry4/4、PCV25/29保持，wet50/58→57/58。剩余4例PCV→wet、1例wet→PCV。

## 6. 本轮新增的证据归纳：单图与多图

只连接已核验候选数与现有预测，没有重新扫描图像或推理：

| OCT组 | 记录数 | 原正确 | 第三模块后正确 | 纠错 | 新错 |
|---|---:|---:|---:|---:|---:|
{gt}

7例纠错中5例只有一张OCT，此时第二模块的中位数修正为恒等。这支持第三模块的现有收益不只是“增加OCT图像数量”；但额外参数/读出优化仍未完全排除，不能直接等于信息论新信息或病灶互补证明。

## 7. 验证证据够到哪里

可以保留：源码流程明确、6152参数、初始化等价、已有两模块完整保留、内部分类/排序收益、单图病例也有收益、复杂DSMIL注意力没有显示必要的额外收益。

尚缺的关键模块归因：同样6152参数、同CE32协议的CLS线性补充头，以及同样6152参数的Patch均值线性补充头。现有大MLP对照不能替代；现有UNIFORM的冗余Conv均值流也不是该完全匹配控制。只补这两项就能更直接区分额外读出容量、Patch来源与最大响应聚合，不必再找第四模块。拟定方案另存，未训练。

仍缺的泛化证据：122已多次开发，上游见过610，dry内部仅4例，患者映射未知，不能称完整链路OOF或独立患者验证。当前CE32版本未对79例或Test作新推理；不得将117/122和过去70/79放在同一分母下比较，更不能合成一张正式测试表。

## 8. 论文定位与停止

稳妥定位：基于既有MaxMIL读出思想，在当前EI中构建低参数、零初始化的局部类别响应补充路径，并用严格对照研究其与CLS全局决策的关系。现有结果支持一个有收益的工程模块与研究线索，尚不足以宣称首创最大值机制、已证明临床病灶定位或独立创新已充分成立。

本轮已完善方法说明、文献技术区别、完整证据矩阵及最小验证缺口。所有新增文件在独立目录；不训练、不改变任何模型，不访问79例或Test，结束后停止。
'''
 write('第三模块方法说明与证据边界.md',report)
 js('independent_verification.json',dict(state='passed',existing_prediction_conditions=len(experiments),N=122,all_ID_labels_aligned=True,all_metrics_recomputed=True,raw_prediction_source_pins_checked=True,module_checkpoint6152_shape_finite_verified=True,source_hashes_match_historical=True,single_OCT_records=67,multi_OCT_records=55,single_OCT_fixes=5,multi_OCT_fixes=2,no_new_errors=True,new_forward=0,training_updates=0,no79=True,no_Test=True))
 js('review_1_sources.json',dict(state='passed',evidence='Current MaxReadout/code and cache export pin checked; originalEI/MSRA hashes match historical source manifest; all10existing122 endpoints source hashes and records aligned; no new data inference'))
 js('review_2_logic.json',dict(state='passed',evidence='No claim originalCLS ignoresPatch; per-class score max selection remains; removal refers only to conditioned bag attention; original2modules stay insidez0; same6152 source/mean controls identified as missing; protocol changes not called architecture benefit'))
 js('review_3_unverified.json',dict(state='passed',evidence='No lesion localization, causal PCV root, originalmax invention, independent generalization or significance claim; source failures disclosed; no new training or automatic next experiment'))
 js('execution_log.json',dict(state='completed',command='D:/python/python.exe build_dossier.py',input_files=READ,input_hashes_unchanged=all(sha(p)==v for p,v in READ.items()),elapsed_seconds=time.monotonic()-START,training=0,forward=0,no79=True,no_Test=True,server_access='NOT_REQUIRED; local dossier only',next='STOP; matched control plan not executed'))
 print(json.dumps(dict(state='completed',conditions=len(experiments),current_delta_pp=delta,single_multi=groups),ensure_ascii=False))
if __name__=='__main__':main()
