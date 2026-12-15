"""Offline cause audit using existing outputs only; no torch/model/optimizer."""
from pathlib import Path
from collections import Counter
import csv,datetime,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];R=ROOT/'reproduction';OLD=R/'ei_oct_deep_evidence_audit_20261025';LOO=R/'ei_oct_redundancy_complementarity_audit_20261025'
READS={};CLASSES=['no_amd','dry_amd','pcv','wet_amd'];start=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def record(p):READS[str(p)]=sha(p);return Path(p)
def read(p):return json.loads(record(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(record(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csvread(p):
 with record(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def softmax(z):
 z=np.asarray(z,dtype='float64');p=np.exp(z-z.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
save('fixed_diagnostic_protocol.json',dict(scope='Existing-array cause audit, not another intervention or module search',time=start,
 questions=['Which lost per-instance quantities actually accompany mean errors?','Which errors cannot be caused by multi-instance averaging?','Does label-free conflict or dispersion specify a reliable correction direction?'],
 predeclared_observables=['K','OCT top1 disagreement','mean pairwise cosine','within-bag centered-logit variance','within-bag feature deviation energy','instance confidence spread'],
 posthoc_only=['true-versus-competitor margins','shared-negative-margin sufficient barrier','existing leave-one-out correction/harm'],
 no_new_predictions=True,no_model_forward=True,no_training=True,no_threshold_search=True,no_weight_fitting=True,no_Test=True,no_new_literature_search=True,
 decision='Do not design a module unless current inference-time evidence supports a correction direction; multiple heterogeneous error mechanisms may remain unresolved'))
# Verify old exported weights/native scores/CSVs before reusing them.
oldmanifest={}
for line in record(OLD/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
 if '  ' in line:
  digest,name=line.split('  ',1);oldmanifest[name]=digest
needed=['readout_state.npz','native_val_components.npz','逐记录类别证据.csv','逐图类别分数.csv','凸组合边界核验.csv','head_export_receipt.json']
for n in needed:
 p=OLD/n;assert n in oldmanifest and sha(p)==oldmanifest[n],n
state=arr(OLD/'readout_state.npz');native=arr(OLD/'native_val_components.npz');prior=csvread(OLD/'逐记录类别证据.csv');views=csvread(OLD/'逐图类别分数.csv')
rows_old={r['record_id']:r for r in prior if r['split']=='val'};views_old={}
for v in views:
 if v['split']=='val':views_old.setdefault(v['record_id'],[]).append(v)
for rows in views_old.values():rows.sort(key=lambda r:int(r['sorted_index']))
assert len(rows_old)==len(views_old)==79 and sum(map(len,views_old.values()))==134
features=arr(R/'ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/val_per_OCT_CLS.npz')
current=arr(R/'nkm_ei_integration_resume_20261103/verified_download/current_val_CLS.npz')
ref=arr(R/'lmf_integration_zero_train_20261104/verified_download/baseline_reproduction.npz')
components=arr(R/'ei_ce_drift_component_diagnostic_20261101/verified_download/BASELINE_components.npz')
assert all(np.array_equal(features[k],current[k]) for k in ['ids','labels','offsets','candidate_counts','features'])
assert all(np.array_equal(native[k],ref[k]) for k in ['ids','labels'])
assert np.array_equal(native['single_final'],ref['single']) and np.array_equal(native['mean_final'],ref['mean'])
assert np.array_equal(components['fused'],ref['mean']) and np.array_equal(components['single'],ref['single'])
assert np.array_equal(native['mean_cfp'],components['score_0']) and np.array_equal(native['mean_oct'],components['score_1'])
assert np.array_equal(native['mean_route'],components['route'])
assert np.array_equal(features['ids'],ref['ids']) and np.array_equal(features['labels'],ref['labels'])
assert (features['offsets'][1:]-features['offsets'][:-1]==features['candidate_counts']).all()
receipt=read(R/'lmf_integration_zero_train_20261104/verified_download/frozen_state_check.json')
assert receipt['before']==receipt['after']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
old_loo_manifest=read(LOO/'server_result_SHA256.json');assert sha(LOO/'loo_outputs.npz')==old_loo_manifest['loo_outputs.npz']
loo_arr=arr(LOO/'loo_outputs.npz');loo=csvread(LOO/'逐图移除贡献明细.csv');assert len(loo)==92
sources=read(LOO/'local_actual_read_files_SHA256.json')
looCSV=LOO/'逐图移除贡献明细.csv'
# The CSV is additionally cross-checked against the native saved score arrays below.
by_loo={}
for r in loo:by_loo.setdefault(r['record_id'],[]).append(r)
assert len(by_loo)==37
ids=ref['ids'];labels=ref['labels'];sp=ref['single'].argmax(1);mp=ref['mean'].argmax(1)
assert (sp==labels).sum()==67 and (mp==labels).sum()==69
assert (features['candidate_counts']==1).sum()==42
records=[];perviews=[];native_errors=[];max_identity_error=0
for i,rid in enumerate(ids):
 rid=str(rid);y=int(labels[i]);a,b=map(int,features['offsets'][i:i+2]);bag=features['features'][a:b].astype('float64');K=len(bag);old=rows_old[rid];vrows=views_old[rid]
 assert len(vrows)==K and int(old['K'])==K and old['mean_prediction']==CLASSES[mp[i]]
 actual_paths=sorted(rid.split(',')[1].split());assert actual_paths==[v['OCT_path'] for v in vrows]
 logits=np.asarray([[float(v[f'OCT_native_logit_{c}']) for c in range(4)] for v in vrows]);affine=bag@state['oct_W'].astype('float64').T+state['oct_b'].astype('float64')
 for j,v in enumerate(vrows):
  assert np.allclose(affine[j],[float(v[f'OCT_float64_affine_logit_{c}']) for c in range(4)],atol=1e-12,rtol=0)
 mean_affine=bag.mean(0)@state['oct_W'].astype('float64').T+state['oct_b'].astype('float64');identity_error=float(np.max(np.abs(mean_affine-affine.mean(0))));max_identity_error=max(max_identity_error,identity_error)
 assert identity_error<1e-12
 p=softmax(logits);pred=logits.argmax(1);centered=logits-logits.mean(1,keepdims=True)
 comp=int(mp[i]) if mp[i]!=y else int(np.argmax(np.where(np.arange(4)==y,-np.inf,native['mean_final'][i])))
 margins=logits[:,y]-logits[:,comp];cfp=components['cls_0'][i].astype('float64')@state['cfp_W'].astype('float64').T+state['cfp_b'].astype('float64')
 barriers=[c for c in range(4) if c!=y and np.max(affine[:,y]-affine[:,c])<0 and cfp[y]-cfp[c]<0]
 if K==1:cos=None
 else:
  n=bag/np.linalg.norm(bag,axis=1,keepdims=True);cos=float((n@n.T)[np.triu_indices(K,1)].mean())
 lrows=by_loo.get(rid,[]);assert len(lrows)==(K if K>1 else 0)
 corrected=0;harmed=0;changed=0
 for r in lrows:
  assert int(r['K'])==K and r['mean_prediction']==CLASSES[mp[i]] and r['single_prediction']==CLASSES[sp[i]]
  zz=np.asarray([float(r[f'LOO_logit_{c}']) for c in range(4)]);pr=CLASSES[int(zz.argmax())];assert pr==r['LOO_prediction']
  assert np.allclose(softmax(zz),[float(r[f'LOO_prob_{c}']) for c in range(4)],atol=1e-14,rtol=0)
  corrected+=int(mp[i]!=y and pr==CLASSES[y]);harmed+=int(mp[i]==y and pr!=CLASSES[y]);changed+=int(pr!=CLASSES[mp[i]])
 category=('correct' if mp[i]==y else 'single_OCT_not_pooling' if K==1 else 'fixed_head_shared_negative_barrier' if barriers else 'mixed_evidence_local_compromise')
 row=dict(record_id=rid,true_class=CLASSES[y],K=K,single_prediction=CLASSES[sp[i]],mean_prediction=CLASSES[mp[i]],mean_correct=bool(mp[i]==y),error_category=category,
  OCT_view_predictions=json.dumps([CLASSES[k] for k in pred]),top1_disagreement=bool(len(set(pred))>1),OCT_true_top1_views=int((pred==y).sum()),
  label_free_mean_cosine=cos,label_free_feature_deviation_energy=float(np.square(bag-bag.mean(0)).sum(1).mean()),label_free_centered_logit_variance=float(np.square(centered-centered.mean(0)).sum(1).mean()),
  label_free_instance_confidence_spread=float(p.max(1).max()-p.max(1).min()),
  posthoc_competitor=CLASSES[comp],posthoc_view_true_margin_min=float(margins.min()),posthoc_view_true_margin_max=float(margins.max()),posthoc_view_true_margin_mean=float(margins.mean()),
  posthoc_sign_flip=bool(margins.min()<0<margins.max()),mean_native_OCT_true_margin=float(native['mean_oct'][i,y]-native['mean_oct'][i,comp]),
  CFP_true_margin=float(native['mean_cfp'][i,y]-native['mean_cfp'][i,comp]),shared_negative_competitors=json.dumps([CLASSES[c] for c in barriers]),
  route_OCT=float(native['mean_route'][i,1]),LOO_corrects=corrected,LOO_harms=harmed,LOO_changes=changed,affine_identity_max_error=identity_error)
 records.append(row)
 for j,v in enumerate(vrows):
  pv=dict(record_id=rid,true_class=CLASSES[y],mean_correct=bool(mp[i]==y),K=K,sorted_index=j,OCT_path=v['OCT_path'],OCT_prediction=CLASSES[pred[j]],posthoc_competitor=CLASSES[comp],posthoc_true_margin=float(margins[j]))
  pv.update({f'OCT_native_logit_{c}':float(logits[j,c]) for c in range(4)});perviews.append(pv)
 if mp[i]!=y:native_errors.append(row)
assert Counter(r['error_category'] for r in native_errors)==Counter({'single_OCT_not_pooling':5,'fixed_head_shared_negative_barrier':3,'mixed_evidence_local_compromise':2})
assert sum(r['LOO_corrects'] for r in records)==2 and sum(r['LOO_harms'] for r in records)==3 and sum(r['LOO_changes'] for r in records)==6
multi=[r for r in records if r['K']>1];good=[r for r in multi if r['mean_correct']];bad=[r for r in multi if not r['mean_correct']]
assert len(good)==32 and len(bad)==5
descriptive=[]
signals=['label_free_mean_cosine','label_free_feature_deviation_energy','label_free_centered_logit_variance','label_free_instance_confidence_spread']
for name,group in [('multi_correct',good),('multi_wrong',bad)]:
 for s in signals:
  v=np.asarray([r[s] for r in group]);descriptive.append(dict(group=name,n=len(group),signal=s,min=float(v.min()),median=float(np.median(v)),mean=float(v.mean()),max=float(v.max())))
conflict_correct=sum(r['top1_disagreement'] for r in good);conflict_wrong=sum(r['top1_disagreement'] for r in bad)
assert conflict_correct==6 and conflict_wrong==4
failure_sets=[('mean_wrong',native_errors),('single_to_mean_corrected',[r for i,r in enumerate(records) if sp[i]!=labels[i] and mp[i]==labels[i]]),('single_to_mean_new_error',[r for i,r in enumerate(records) if sp[i]==labels[i] and mp[i]!=labels[i]]),('LOO_label_changes',[r for r in records if r['LOO_changes']>0])]
table('全部79例原因分解.csv',records);table('全部134张OCT类别证据.csv',perviews);table('10例错误分层.csv',native_errors);table('无标签可观察量分布.csv',descriptive)
for name,group in failure_sets:table(name+'.csv',group)
save('summary.json',dict(single_correct=67,mean_correct=69,single_OCT_errors=5,multi_OCT_errors=5,pooling_local_compromise=2,multi_fixed_head_barrier=3,multi_correct=32,multi_correct_with_conflict=conflict_correct,multi_wrong_with_conflict=conflict_wrong,LOO_interventions=92,LOO_corrections=2,LOO_new_errors=3,LOO_prediction_changes=6,affine_identity_max_error=max_identity_error,source_features_old_current_exact=True,old_current_predictions_exact=True,
 causality='Local deterministic readout interventions, not training cause or clinical lesion attribution',reliability='No fitted signal, threshold, weight or error predictor. Disagreement flags risk but does not tell which view or class is correct.',decision='NO_GO_NEW_MODULE; two local compromise cases do not establish a common pooling cause for10 errors'))
save('inputs_SHA256.json',READS)
single_cases='、'.join(Path(r['record_id'].split(',')[0]).name for r in native_errors if r['K']==1)
barrier_cases='、'.join(Path(r['record_id'].split(',')[0]).name for r in native_errors if r['error_category']=='fixed_head_shared_negative_barrier')
mix=[r for r in native_errors if r['error_category']=='mixed_evidence_local_compromise']
details=[]
for r in mix:details.append(f"- {Path(r['record_id'].split(',')[0]).name}，K={r['K']}，真实{r['true_class']}、均值预测{r['mean_prediction']}；逐图OCT预测{r['OCT_view_predictions']}；真类相对{r['posthoc_competitor']}的逐图边际范围[{r['posthoc_view_true_margin_min']:.6f}, {r['posthoc_view_true_margin_max']:.6f}]，均值原生OCT头边际{r['mean_native_OCT_true_margin']:.6f}，已有逐图移除能纠正{r['LOO_corrects']}次。")
report=f'''# 均值池化到底丢了什么：当前基线错误原因复核

## Material Passport
零训练、已有数组和已有逐图干预的离线复核。没有模型前向、反向、参数更新、Test访问或新规则拟合。当前基线仍为EI＋MSRA＋多OCT均值池化69/79，单图67/79。79例重复开发、患者独立性未知，结果属于探索性诊断。

## 核心结论
查到一个真实的局部机制：**均值只保留类别证据的平均水平，丢弃“不同OCT分别支持哪一类、支持强弱与方向如何分布”这些实例分布信息。** 两条PCV错误确实存在正确方向证据被相反强分数折中的现象。但当前10条错误不能统一归因于它：5条是单OCT，另外3条在固定分类头下各张都缺少对关键错误类的正向真类证据。
因此结论不是“没有丢信息”，而是“确有信息被压缩，也有两条局部损失证据，但尚不能识别一条未知标签时可靠、能保护原正确样本的修正方向”。本轮NO-GO新模块，不以新命名填补证据缺口。

## 1. 与历史审计的关系与来源
复用了10月25日逐图原生分数、92次移除，以及11月3日至4日当前缓存；没有重跑已做实验。旧权重导出/数组/CSV的历史SHA、正式79条ID标签与顺序、全部134条逐图路径均核对。旧逐图CLS与当前CLS逐值相同，旧单图/均值预测及两模态头、路由与当前组件也逐值相同。因此引用旧干预有当前版本的数值依据，不是把不同权重输出拼接。
本轮新增的是统一的“信息损失—10例错误分层—推理可观察量”对照表，不把旧发现包装为新实验。原10月25日审计已给出冲突校正NO-GO，本轮没有回避它的反证。

## 2. 数学上丢失了什么
原OCT头是仿射层W h+b，聚合后没有额外非线性，所以f(mean(h))=mean(f(h))。用既有特征和既有权重做FP64矩阵算术，79条最大误差{max_identity_error:.3e}。这只是线性等式核验，不是模型推理或新预测。已有原生BF16分数保留原精度，不拿FP64参考替换正式成绩。
平均后保留四类平均分，但不显式保留实例间方差、分歧、极值及哪张提供某种证据。举例（仅数学示意，不是新病例）：真类与竞争类边际[-4,+3]和[-0.5,-0.5]均值都是-0.5，前者有相反方向证据，后者没有；单凭均值无法唯一分辨两者。
序列顺序也不会被均值编码，但当前文件排序没有可信物理位置映射，因此不能声称已发现“中心切片/周边切片信息丢失”。K也不在均值向量里显式编码，但本轮不能证明数量本身具有独立诊断价值。CLS只保留整图表征，未测病灶位置、质量和组织对应，不能将这些统计量直接叫作病灶信息。
最终EI路由取concat(CFP CLS,OCT均值CLS)，所以最终logits不是逐图最终logits的简单均值；路由也会变化。两分支已经经过INT，不是独立单模态证据。

## 3. 10条错误拆解：哪些真能怪池化
|类别|数量|实际证据|均值替代模块能否据此修复|
|---|---:|---|---|
|只有一张OCT|5|K=1，均值等于原CLS，未发生多图冲突压缩|保留单图恒等的池化无法改变它们|
|多图、固定头共同负边际|3|对至少一个竞争类，全部OCT及CFP真类边际均负|非负共享实例权重＋原非负模态路由不能在实数仿射形式下翻转该边界|
|多图、正确与错误方向证据折中|2|逐图边际正负并存，已有特定移除能改对|局部有调整空间，但缺少不知道标签时信谁的可靠依据|

单图错误：{single_cases}。
多图共同负边际：{barrier_cases}。
上述3条边界只约束固定特征/头＋共享非负凸池化，不证明疾病不可识别，不排除改变表示或分类边界后改善；但LMF新头的失败也未证明后者有效。

## 4. 两条局部平均损失
'''+ '\n'.join(details)+f'''

这两条是对当前模型类别证据的解释，不证明某张图像无效、有害或遗漏真实病灶。真实标签只用于事后诊断，不可转成未来推理输入。
同时必须保留相反案例：均值纠正的5141、5342及5684也存在逐图类别分歧，分别来自[PCV,wet]和[wet,PCV,PCV]模式。5684与仍错的4699具有相同投票模式，却一对一错；仅靠发现分歧、多数票或保留强图像，没有得到统一修正依据。

## 5. 丢失的差异是否可用于可靠修正
37条多图中，错误5条有4条OCT top1分歧，正确32条也有6条分歧。描述上分歧与错误有关联，但“有冲突”没有告诉我们应该相信哪张、应该推向哪个类别。若对10条分歧记录一律干预，也会触及6条原正确记录；不能以标签事后挑出4条错误来论证可部署规则。
均值余弦、特征离均能量、中心化类别分数方差、逐图最大概率跨度，均在全部37条多图的正确/错误组描述，见无标签可观察量分布.csv。没有为它们拟合阈值、权重或错误预测器，也没有报告挑选最有利的分箱。分布差异只能是线索，当前5条多图错误无法证明稳定的可靠性判断。
已有92次逐图移除，2次改对、3次把正确改错、1次改变错误类别。它们是同37条记录的相关干预，不是92个独立病例，也没有把逐例选择最佳删图拼成新模型成绩。

## 6. 为什么LMF没有解决这一点
LMF接收的是CFP CLS和已经平均的OCT CLS，并未得到上述逐图分布。因此不能仅靠乘性交互重建被压缩掉的任意实例分歧；它可以学习新的统计关联，但没有这些信息的唯一恢复保证。它还替换原分类读出，实际带来dry/PCV误判增加。其训练拟合良好但开发表现退化，不能归为无梯度；也不能把失败唯一归因于均值压缩。
ABMIL虽接触逐图特征，但每张图一个四类共享非负标量，对共同负边际3例仍有上述范围限制。既有147步仅微小排序变化，无纠错；本轮没有追加训练或推广为“所有注意力都无效”。

## 7. 原因结论与停止
已确认：更多OCT提供额外模型证据，均值有3纠正/1新增错误；两条仍错记录存在局部证据平均折中；5条单图错误不由多图平均造成；3条多图错误不是简单重分配现有共享正权重就能解释的。
合理解释：剩余错误混合了证据选择问题、现有特征/固定头的类别边界问题和有限训练数据问题，不能找一个统一聚合模块强行覆盖。
尚缺：在没有真实标签时，能够判断哪张、哪类证据可信的独立依据；病灶/质量或物理位置标注；未经反复开发的评价记录。方差、冲突、置信度本身都不等于可靠性。
当前最值得研究的具体问题仅为“正确与错误方向证据混合时，如何辨认修正方向并保护原正确记录”，不是“再换一个更复杂池化”。当前证据不足以开发一个有明确可靠性依据的新模块，NO-GO。若继续，应先补充独立的实例质量/病灶判断或可信未开发记录，在不改模型下核查该方向，而不是用79例标签拟合规则。
本轮结束，不训练、不新增推理、不访问Test、不自动检索新模块或进入下一实验。
'''
with (H/'均值池化信息损失与错误原因报告.md').open('x',encoding='utf-8') as f:f.write(report)
save('三级串行自审.json',dict(reviews=[dict(stage=1,name='信源',pass_=True,evidence='Old/current arrays, feature order, IDs, native head and route outputs equal; historical SHA checked before use.'),dict(stage=2,name='逻辑',pass_=True,evidence='10errors=5single+3fixed-head-barrier+2local-compromise; all37bags/all79records/all134views covered;6 beneficial/conflicting correct cases and adverseLOO retained.'),dict(stage=3,name='未证实信息',pass_=True,evidence='No lesion, patient, physical sequence, universal root cause, deployable correction or novel module claim. Algebraic sufficient bound is conditional. All development findings exploratory.')],new_model_forwards=0,backward=0,updates=0,thresholds_fitted=0,Test_access=0,decision='NO_GO_NEW_MODULE'))
assert all(sha(p)==digest for p,digest in READS.items())
save('execution_log.json',dict(start=start,finish=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),read_files=list(READS),operations=['Historical SHA and current exact-alignment verification','Existing logits and LOO CSV recomputation','Existing feature/weight affine arithmetic only','All-record error partition and descriptive statistics'],GPU=False,model_forward=0,training=0,Test_access=0,protected_inputs_unchanged=True))
with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(H.iterdir()):
  if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
print(json.dumps(dict(state='COMPLETED',summary=read(H/'summary.json'),report=str(H/'均值池化信息损失与错误原因报告.md')),ensure_ascii=False))
