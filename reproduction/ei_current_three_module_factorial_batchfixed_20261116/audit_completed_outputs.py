"""Post-fit independent numeric audit. No optimizers, gradients or EI forward."""
from pathlib import Path
import sys,json,csv,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support,average_precision_score,roc_auc_score,confusion_matrix
from route_residual import RouteConditionedResidual,apply_route_residual
from matched_readout import MatchedContextReadout
from selector import FixedActionSelector
from candidate_input import raw_view,normalize

O=Path(__file__).resolve().parent;B=O.parent;R=O/'final_review'
R.mkdir(exist_ok=False);started=time.perf_counter();reads={}
CN=['no_amd','dry_amd','pcv','wet_amd']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);reads[str(p)]=sha(p);return p
def load(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wj(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(p,x):
    assert x
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def tt(a):return torch.from_numpy(a.copy())
def model(cls,p):
    m=cls().eval();m.load_state_dict(torch.load(reg(p),map_location='cpu',weights_only=True)['state_dict'])
    for q in m.parameters():q.requires_grad_(False)
    return m
@torch.inference_mode()
def split_eval(m,f,o,g,splits,c=None):
    delta=torch.empty((len(f),1));route=torch.empty((len(f),2));z=torch.empty((len(f),4))
    for ix in splits:
        d=m(f[ix],o[ix],g[ix]) if c is None else m(c[ix],f[ix],o[ix],g[ix])
        delta[ix]=d['delta'];route[ix]=d['route'];z[ix]=d.get('prediction',d.get('logits'))
    return delta,route,z

torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)
split=rj(B/'trust4conflict_prior_anchor_repair_20261114/split_locked.json')
fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices']);splits=[fit,hold]
assert len(set(fit)&set(hold))==0 and set(np.r_[fit,hold])==set(range(610))
data=B/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
on=load(data/'MSRA_ON_train610.npz');off=load(data/'MSRA_OFF_train610.npz')
assert np.unique(on['ids']).size==610
for k in ['ids','labels','counts','offsets','OCT_paths']:assert np.array_equal(on[k],off[k])
assert on['offsets'][0]==0 and on['offsets'][-1]==len(on['OCT_paths'])==952
assert np.array_equal(np.diff(on['offsets']),on['counts'])
assert on['ids'][fit].tolist()==split['fit_ids'] and on['ids'][hold].tolist()==split['holdout_ids']
assert np.isfinite(on['OCT_per_view_CLS']).all() and np.isfinite(off['OCT_per_view_CLS']).all()
metrics=rows(O/'complete_metrics.csv');classrows=rows(O/'per_class_metrics.csv')
sources=rows(O/'source_manifest.csv')
for s in sources:assert sha(reg(s['path']))==s['SHA256_before']==s['SHA256_after']
arrays={s:load(O/f'{s}_all8_predictions.npz') for s in ['fit488','internal122']}
outputs={}
for arm in [f'M{a}{b}{c}' for a in [0,1] for b in [0,1] for c in [0,1]]:
    out=np.empty((610,4),np.float32)
    for sub,ix in zip(['fit488','internal122'],splits):
        q=arrays[sub];assert np.array_equal(q['record_ids'],on['ids'][ix]) and np.array_equal(q['labels'],on['labels'][ix])
        assert q[arm+'_logits'].dtype==np.float32 and np.isfinite(q[arm+'_logits']).all();out[ix]=q[arm+'_logits']
    outputs[arm]=out
replay=[]
for a,b in [(0,0),(1,0),(0,1)]:
    arm=f'M{a}{b}1';z=on if a else off;d=O/'readouts'/arm
    f=tt(z['CFP_logits'] if b else z['single_CFP_logits']);o=tt(z['corrected_OCT_logits'] if b else z['single_OCT_logits']);g=tt(z['route'] if b else z['single_route'])
    base=z['baseline_logits'] if b else z['single_logits']
    assert np.array_equal(base,outputs[f'M{a}{b}0'])
    anchor=model(RouteConditionedResidual,d/'anchor/terminal.pt')
    delta,_,_=split_eval(anchor,f,o,g,splits)
    k=rj(d/'anchor/safe_scale.json')['kappa'];ga=apply_route_residual(g,delta*np.float32(k));za=(torch.stack((f,o),1)*ga[:,:,None]).sum(1)
    tr=load(d/'frozen_transforms.npz')
    s=np.concatenate((f.numpy()-f.numpy().mean(1,keepdims=True),o.numpy()-o.numpy().mean(1,keepdims=True),g.numpy()),1).astype(float)
    cls=np.concatenate((z['CFP_CLS'],z['OCT_mean_CLS'] if b else z['OCT_first_CLS']),1).astype(float)
    ss=(s@tr['score_projection']-tr['score_mean'])/tr['score_scale'];hh=(cls@tr['CLS_projection']-tr['CLS_mean'])/tr['CLS_scale']
    c=((ss+hh-tr['augmented_mean'])/tr['augmented_scale']).astype(np.float32)
    raw=model(MatchedContextReadout,d/'RAW/terminal.pt');_,gp,zp=split_eval(raw,f,o,ga,splits,tt(c))
    end=load(d/'action_endpoints.npz')
    for key,t in [('anchor_logits',za),('anchor_route',ga),('candidate_logits',zp),('candidate_route',gp)]:assert np.array_equal(t.numpy(),end[key]),(arm,key)
    x=normalize(raw_view(za.numpy(),zp.numpy(),ga.numpy(),gp.numpy()),tr['selector_mean'],tr['selector_scale'])
    sel=model(FixedActionSelector,d/'selector/terminal.pt');score=torch.empty(610)
    for ix in splits:score[ix]=sel(tt(x[ix]))
    final,ad=sel.choose(score,za,zp)
    assert np.array_equal(score.numpy(),end['selection_score']) and np.array_equal(ad.numpy(),end['selection_adopt'])
    assert np.array_equal(final.numpy(),outputs[arm])
    replay.append(dict(arm=arm,all610_logits_exact=True,all_intermediate_endpoints_exact=True,parameter_updates=0))
for sub,ix in zip(['fit488','internal122'],splits):
    old=load(B/f'route_l2d_candidate_conditioned_screen_20261115/run/{sub}_predictions.npz')
    assert np.array_equal(outputs['M111'][ix],old['R2_logits'])
recomputed=[];cmall={};maxdiff=0.
for sub,ix in zip(['fit488','internal122'],splits):
    y=on['labels'][ix]
    for arm,z610 in outputs.items():
        z=z610[ix].astype(np.float64);e=np.exp(z-z.max(1,keepdims=True));p=e/e.sum(1,keepdims=True);pred=p.argmax(1)
        pp,rr,ff,support=precision_recall_fscore_support(y,pred,labels=range(4),zero_division=0)
        cm=confusion_matrix(y,pred,labels=range(4));tp=cm.diagonal();tn=len(y)-cm.sum(0)-cm.sum(1)+tp
        spec=tn/(len(y)-cm.sum(1));s2=np.divide(2*rr*spec,rr+spec,out=np.zeros(4),where=(rr+spec)>0)
        ap=[average_precision_score(y==k,p[:,k]) for k in range(4)];auc=[roc_auc_score(y==k,p[:,k]) for k in range(4)]
        calc=dict(correct=int((y==pred).sum()),mAP=np.mean(ap),mAUC=np.mean(auc),mS2=np.mean(s2),Precision=pp.mean(),Recall=rr.mean(),F1=ff.mean(),accuracy=(y==pred).mean())
        old=next(t for t in metrics if t['subset']==sub and t['arm']==arm)
        for k,v in calc.items():
            diff=abs(float(v)-float(old[k]));maxdiff=max(maxdiff,diff);assert diff<1e-14,(sub,arm,k,diff)
        for k,cn in enumerate(CN):
            cr=next(t for t in classrows if t['subset']==sub and t['arm']==arm and t['class_name']==cn)
            assert json.loads(cr['confusion_matrix_row'])==cm[k].tolist()
            for key,v in [('AP',ap[k]),('AUC',auc[k]),('Precision',pp[k]),('Recall',rr[k]),('F1',ff[k])]:assert abs(float(cr[key])-v)<1e-14
        recomputed.append(dict(subset=sub,arm=arm,**{k:float(v) if k!='correct' else v for k,v in calc.items()}));cmall[sub+'_'+arm]=cm.tolist()
edges=[];flips=[]
for sub,ix in zip(['fit488','internal122'],splits):
    y=on['labels'][ix]
    for arm in sorted(outputs):
        for bit in range(3):
            if arm[bit+1]!='0':continue
            new=arm[:bit+1]+'1'+arm[bit+2:];p0=outputs[arm][ix].argmax(1);p1=outputs[new][ix].argmax(1)
            corr=(p0!=y)&(p1==y);harm=(p0==y)&(p1!=y)
            m0=next(q for q in recomputed if q['subset']==sub and q['arm']==arm);m1=next(q for q in recomputed if q['subset']==sub and q['arm']==new)
            edges.append(dict(subset=sub,added_module=f'M{bit+1}',before=arm,after=new,corrected=int(corr.sum()),new_errors=int(harm.sum()),net_correct=int(corr.sum()-harm.sum()),changed_predictions=int((p0!=p1).sum()),mAP_change_pp=100*(m1['mAP']-m0['mAP']),mAUC_change_pp=100*(m1['mAUC']-m0['mAUC']),Macro_F1_change_pp=100*(m1['F1']-m0['F1'])))
            for j in np.flatnonzero(p0!=p1):
                flips.append(dict(subset=sub,before=arm,after=new,record_id=str(on['ids'][ix[j]]),true_class=CN[y[j]],old_prediction=CN[p0[j]],new_prediction=CN[p1[j]],corrected=bool(corr[j]),new_error=bool(harm[j])))
wc(R/'metrics_independently_recomputed.csv',recomputed);wc(R/'conditional_module_effects.csv',edges);wc(R/'changed_records_on_all_edges.csv',flips)
wj(R/'all_confusion_matrices.json',cmall)
audit=dict(state='PASS_SAVED_OUTPUTS_AND_REPLAY',trainable_parameter_updates=0,EI_forward_calls=0,metric_max_difference=maxdiff,
    new_arm_checkpoint_replay=replay,canonical_M111_matches_saved_R2=True,all_source_hashes_unchanged=True,
    fit_support=np.bincount(on['labels'][fit],minlength=4).tolist(),internal_support=np.bincount(on['labels'][hold],minlength=4).tolist(),
    upstream_internal_records_previously_used_in_EI_and_MSRA_training=True,patient_independence='UNKNOWN',OOF=False,Test_access=False,DEV79_access=False,
    elapsed_seconds=time.perf_counter()-started)
wj(R/'independent_review.json',audit)
cw=rows(O/'actual_training_budget.csv');gpu=rj(data/'export_completed.json');local=rj(O/'completed.json')
def table(sub):
    lines=['|组合|正确数|Accuracy|mAP|mAUC|Macro-F1|mS2|','|---|---:|---:|---:|---:|---:|---:|']
    for t in recomputed:
        if t['subset']!=sub:continue
        n=488 if sub=='fit488' else 122
        lines.append('|'+t['arm']+f"|{t['correct']}/{n}|"+'|'.join(f'{100*t[k]:.4f}%' for k in ['accuracy','mAP','mAUC','F1','mS2'])+'|')
    return '\n'.join(lines)
report='''# 当前 EI 三模块八组合消融报告

本轮已完成预固定的8组合分阶段消融，使用服务器导出的冻结上游结果和本地历史一致的CPU小头训练环境。没有访问Test，没有再次评价原79例开发集。完整方案M111没有重训或重新选模，已逐值复现既有R2。

## 模块及实验边界

- M1：现有MSRA，使用已训练147步的适配器快照；关闭时使用原实现的适配器旁路，重新运行全部依赖路径。
- M2：多OCT逐图CLS均值与中心化中位数分数修正的整体；关闭时恢复排序首张OCT，真正同时关闭多图均值与稳健修正。
- M3：完整病例条件动作选择路径，包括学习锚点、拟合集安全幅度、分数加CLS候选修正、候选条件线性选择器。关闭时同时去除上述路径。末端9参数不能代表完整模块的参数或计算量。

本表是冻结EI和已学习MSRA的分阶段组件消融，**不是8次端到端等计算预算训练**。M1训练快照复用；M3在3种新上游条件下按同一配方重新拟合，完整M111复用既有终点。各组共同预算上限，触发预定早停后实际更新数可以不同，不能称实际计算量相同。

正式训练池610条唯一记录固定分为小头拟合488条与内部122条。内部122条未参与本轮新增小头拟合，但上游EI和MSRA已见过这些记录，并且内部结果此前已多轮使用；**不是完整链路折外预测，也不是独立泛化证据**。患者身份映射仍为UNKNOWN。类别顺序no_amd、dry_amd、pcv、wet_amd；拟合支持为%s，内部支持为%s。dry内部仅4条，不能据此宣称稳定的类别泛化。

## 内部122例主表

%s

## 拟合488例表（不能充当泛化结果）

%s

## 直接观察到的模块作用与取舍

1. M000→M100：内部正确数98→110；MSRA在该冻结快照比较中有明显分类增益，同时PCV召回27/29→25/29、wet召回36/58→50/58，不能描述为所有类别同时改善。
2. M100→M110：内部仍为110/122，完整混淆矩阵相同但个别病例有互换；mAP从97.1121%%降至96.9069%%。本内部样本未重现第二模块在原79例上的整体排序收益，不能混用两批样本的分数或隐去这一反例。
3. M110→M111：内部110→116，纠正6条且未新增错误，6条均为wet；mAP增加0.4970个百分点，Macro-F1增加7.8955个百分点；PCV保持25/29、dry保持4/4、no_amd保持31/31，wet由50/58增至56/58。拟合侧449→454同时存在8条纠错和3条新增错误，原完整拟合保护失败并未被本次消融修复。
4. M100→M101：第三模块在没有第二模块时仍从110升至114，说明其收益不完全依赖第二模块。
5. M101→M111：加入第二模块后114→116，纠正3条、新增1条，mAP由97.6753%%降至97.4040%%，mAUC也略降。完整方案正确数和Macro-F1最高，但**mAP、mAUC不是全部组合最高**。不能把三模块写成每项指标单调叠加。
6. 无MSRA时M3只使M000的98升至99、M010的98升至100，而mAP均下降。收益具有上游依赖，不能宣称第三模块普适有效。

以上逐边配对记录见conditional_module_effects.csv和changed_records_on_all_edges.csv，完整四类AP、AUC、P/R/F1及混淆矩阵见上级per_class_metrics.csv与本目录all_confusion_matrices.json。

## 执行与复核

服务器RTX3090冻结上游导出成功耗时%.3f秒（约%.5f GPU小时），峰值已分配显存%.3f GiB，未更新EI或MSRA参数。首次因启动环境漏掉原EI_USE_SDPA=1而未通过610条历史数组等价检查，保留失败日志后在独立目录恢复原设置；没有放宽精度门槛。成功导出全部MSRA-on历史数组逐值相同；MSRA-off自然重算下游。

本地CPU小头执行成功耗时%.3f秒，新增接受更新共%d次，不是预定1800次上限全部执行；M001为24次、M101为447次、M011为200次。M001和M011候选生成在第1次机会即没有共同下降方向，RAW保持零修正，当前动作没有偏好，选择头保持零初始化、实际0次更新；仍有补充模态偏好但按固定协议未强行开启选择器。M101锚点81次、RAW166次、选择器200次。详细早停原因和目标数见actual_training_budget.csv。

首次本地预检使用合并610批次，不能逐值复现历史488和122分批读出；该次尚未启动新增拟合。保留失败目录并恢复原批次布局后通过严格逐值检查。未增加随机种子、搜索权重、改变接受条件或追跑低分组。

后处理审计独立用sklearn从保存logits计算Softmax及所有总体指标，最大差值%.3g；3个新M3组合均从保存检查点、冻结变换和原488/122批次重建全部610条端点及最终logits，逐值相同。M111与原R2逐值相同；输入源码及检查点哈希未变。审计没有反向传播、参数更新或原EI前向。

## 结论与停止

本次在同一内部样本上支持：完整三模块方案比EI、EI加MSRA及前两模块有额外分类纠错，第三模块在有MSRA的两个条件下都增加了正确分类数。它不证明第三模块的所有内部机制均不可替代，也不能单凭8组合结果确立原创性或独立泛化。

第二模块的收益存在样本及上下文依赖，当前内部集上单独加入第二模块并未提高正确数，完整三模块的排序指标也不是最优；这些结果必须随论文主表披露。保留当前固定完整方案，不依据本表重新挑选M101为主方案或继续调参。本轮结束，不自动启动新实验。
'''%(audit['fit_support'],audit['internal_support'],table('internal122'),table('fit488'),gpu['elapsed_seconds'],gpu['elapsed_seconds']/3600,gpu['peak_allocated_bytes']/2**30,local['elapsed_seconds'],local['new_updates'],maxdiff)
with (R/'当前三模块八组合消融报告.md').open('x',encoding='utf-8') as f:f.write(report)
wc(R/'audit_input_SHA256.csv',[dict(path=p,SHA256_before=h,SHA256_after=sha(p),unchanged=sha(p)==h) for p,h in reads.items()])
wj(R/'execution_log.json',dict(command='D:/python/python.exe '+str(O/'audit_completed_outputs.py'),mode='read-only saved array audit and CPU tiny-head replay',input_files=list(reads),no_optimizer=True,no_backward=True,no_new_training=True,no_Test=True,no_DEV79=True,elapsed_seconds=time.perf_counter()-started))
files=sorted(p for p in O.rglob('*') if p.is_file())
with (R/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in files:f.write(sha(p)+'  '+p.relative_to(O).as_posix()+'\n')
print(json.dumps(audit,ensure_ascii=True,indent=2))
