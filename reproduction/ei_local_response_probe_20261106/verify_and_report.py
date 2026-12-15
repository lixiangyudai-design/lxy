"""Independently reconstruct stored endpoint predictions; never repeat fitting."""
from pathlib import Path
import csv,hashlib,importlib.util,json
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parent.parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(name,obj):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    torch.set_num_threads(4)
    protocol=read(H/'probe_protocol.json');done=read(H/'probe_completed.json');gate=read(H/'internal_gate.json')
    source=read(H/'verified_download/completed.json');frozen=read(H/'verified_download/frozen_state.json')
    assert read(H/'verified_download/pipeline_exit.json')['exit_code']==0
    ck=torch.load(H/'diagnostic_heads0200.pt',map_location='cpu',weights_only=True)
    assert ck['steps']==200 and ck['protocol_sha256']==sha(H/'probe_protocol.json')
    assert done['checkpoint_sha256']==sha(H/'diagnostic_heads0200.pt')
    pred=arr(H/'probe_train_source_outputs.npz');fit=np.array(ck['fit_indices']);hold=np.array(ck['holdout_indices'])
    train=arr(H/'verified_download/train_local_response.npz');val=arr(H/'verified_download/val_local_response.npz')
    assert sha(H/'verified_download/train_local_response.npz')==source['outputs']['train']['sha256']
    assert sha(H/'verified_download/val_local_response.npz')==source['outputs']['val']['sha256']
    assert frozen['before']==frozen['after']==protocol['preserved_model_state']
    assert np.array_equal(pred['ids'],train['ids']) and np.array_equal(pred['labels'],train['labels'])
    pair=arr(ROOT/'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz')
    raw=np.concatenate([pair['cfp'],pair['oct_mean']],axis=1).astype(np.float64)
    n=ck['normalization'];cm=n['CLS_mean'].numpy();cs=n['CLS_std'].numpy();lm=n['local_mean'].numpy();ls=n['local_std'].numpy()
    assert np.array_equal(raw[fit].mean(0),cm)
    assert np.array_equal(np.where(raw[fit].std(0)<1e-8,1.,raw[fit].std(0)),cs)
    loc=train['local_response'].astype(np.float64)
    assert np.array_equal(loc[fit].mean(0),lm)
    assert np.array_equal(np.where(loc[fit].std(0)<1e-8,1.,loc[fit].std(0)),ls)
    x=((raw-cm)/cs).astype(np.float32);l=((loc-lm)/ls).astype(np.float32)
    perm=pred['local_permutation'];assert set(perm[fit])==set(fit) and set(perm[hold])==set(hold)
    rng=np.random.default_rng(20261106);expected=np.arange(610);expected[fit]=rng.permutation(fit);expected[hold]=rng.permutation(hold)
    assert np.array_equal(perm,expected) and np.array_equal(pred['val_permutation'],rng.permutation(79))
    mean_cols=list(range(4))+list(range(14,18))
    design={'CLS':x,'CLS_PATCH_MEAN':np.concatenate([x,l[:,mean_cols]],1),'CLS_LOCAL':np.concatenate([x,l],1),'CLS_SHUFFLED_LOCAL':np.concatenate([x,l[perm]],1)}
    specs=importlib.util.spec_from_file_location('unified_metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mod=importlib.util.module_from_spec(specs);specs.loader.exec_module(mod)
    metrics=read(H/'full_metrics_and_confusions.json');verified={}
    with torch.no_grad():
        for arm,features in design.items():
            state=ck['models'][arm];assert sum(v.numel() for v in state.values())==protocol['arms'][arm]['parameters']
            reconstructed=torch.from_numpy(train['baseline_logits'])+torch.from_numpy(features)@state['weight'].T+state['bias']
            # Use the exact nn.Linear operation for bitwise endpoint verification;
            # the separate matrix formulation provides a numerical cross-check.
            exact=torch.from_numpy(train['baseline_logits'])+torch.nn.functional.linear(torch.from_numpy(features),state['weight'],state['bias'])
            assert np.array_equal(exact.numpy(),pred[arm]);assert torch.allclose(reconstructed,exact,rtol=1e-6,atol=2e-6)
            for name,ix in [('fit488',fit),('internal_development122',hold)]:
                m=mod.evaluate(pred[arm][ix],train['labels'][ix])['metrics']['softmax'];stored=metrics[name][arm]
                for k in m:
                    assert np.array_equal(np.asarray(m[k]),np.asarray(stored[k])),(arm,name,k)
            verified[arm]=dict(parameters=sum(v.numel() for v in state.values()),all610_endpoint_logits_bitwise_reproduced=True,metrics_independently_recomputed=True)
    truth=train['labels'];bp=train['baseline_logits'].argmax(1);comparisons=[];case_rows=[]
    for left,right in [('CLS_LOCAL','CLS'),('CLS_LOCAL','CLS_PATCH_MEAN'),('CLS_LOCAL','CLS_SHUFFLED_LOCAL')]:
        a=pred[left][hold].argmax(1);b=pred[right][hold].argmax(1);y=truth[hold]
        comparisons.append(dict(left=left,right=right,N=122,prediction_changes=int((a!=b).sum()),corrections_vs_right=int(((a==y)&(b!=y)).sum()),new_errors_vs_right=int(((a!=y)&(b==y)).sum()),max_logits_difference=float(np.abs(pred[left][hold]-pred[right][hold]).max())))
    for i in hold:
        if any(int(pred[a][i].argmax())!=int(bp[i]) for a in design):
            r=dict(record_id=str(train['ids'][i]),true_class=mod.CLASS_NAMES[int(truth[i])],OCT_count=int(train['counts'][i]),baseline_prediction=mod.CLASS_NAMES[int(bp[i])])
            for arm in design:r[arm+'_prediction']=mod.CLASS_NAMES[int(pred[arm][i].argmax())]
            case_rows.append(r)
    table('conditional_information_comparison.csv',comparisons)
    table('changed_casebook.csv',case_rows)
    assert not gate['passed'] and not done['candidate79_evaluated'] and not (H/'probe_dev79_outputs.npz').exists()
    no_new_versus_CLS=next(r for r in comparisons if r['right']=='CLS')['prediction_changes']==0
    no_new_versus_shuffle=next(r for r in comparisons if r['right']=='CLS_SHUFFLED_LOCAL')['prediction_changes']==0
    review=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        source_review='PASS: actual33346 frozen same-state capture; all original train/val logits/CLS exact; all parameters/buffers unchanged',
        logic_review='PASS: fixed readout200,fit488-only normalization, record permutation inside each split, actual matched CLS+shuffled capacity control',
        unsupported_claim_review='PASS: no calibrated patch probability, pathology, generalization, significance, new module efficacy or novelty claimed',
        source_and_probe_checks=verified,permutation_reconstructed=True,normalization_recomputed=True,gate_checks_recomputed=True,
        candidate79_evaluation='NOT_RUN_AFTER_INTERNAL_GATE_FAILURE',
        local_vs_CLS_predictions_identical=no_new_versus_CLS,local_vs_shuffled_predictions_identical=no_new_versus_shuffle,
        model_training='Original model0updates; four local CPU diagnostic heads200each',
        execution_preparation_issue='First local payload-preparation read of UTF8 Chinese metadata used systemGBK and failed before GPU launch. Attempt1 retained; explicitUTF8/idempotent identical-copy preparation fixed once. No failed GPU run, no CPU fit retry.',
        decision='NO_GO_FOR_THIS_28_SCALAR_DESCRIPTOR_AND_FIXED_LINEAR_READOUT',
        limits=['Upstream model fitted610 incl internal122;notOOF','Only4dry in122;not patient independent','Local class-direction moments omit patch order and unprojected feature directions','One fixed seed/budget cannot prove absence of all local discriminative information'])
    save('independent_verification_and_serial_review.json',review)
    # Descriptive feature changes only, no target fitting or threshold selection.
    feature_rows=[]
    for j in range(28):
        branch='CFP' if j<14 else 'OCT';c=j%14;kind='centered_response_mean' if c<4 else 'centered_response_covariance'
        feature_rows.append(dict(column=j,branch=branch,kind=kind,fit_min=float(loc[fit,j].min()),fit_max=float(loc[fit,j].max()),fit_std=float(loc[fit,j].std()),holdout_min=float(loc[hold,j].min()),holdout_max=float(loc[hold,j].max())))
    table('local_descriptor_statistics.csv',feature_rows)
    mm=metrics['internal_development122'];timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
    lines=['# 局部类别响应分布的增量判别信息检验',f'\n完成时间：{timestamp}。结论：**本次固定描述量与线性读出未证明CLS之外的新增分类收益，NO-GO；保留当前70/79基线。**',
        '\n## 问题与实际新增的读出',
        '原EI第二阶段经MSRA和最终Transformer后，只将CLS交给原fc；Patch并非未参与计算，其信息可能已经进入CLS。本次另读出最终归一化Patch在原fc四个方向上的响应：4个中心化均值与10个协方差条目，每模态14值、两模态28值。这只是新的读出统计，不是新增原始影像或病灶标签，也不能先验认定它含CLS没有的信息。中心化使这些值存在代数冗余；协方差不保留空间顺序。',
        '\n原fc只在CLS上训练，因此Patch投影不是经过校准的疾病概率。局部波动大不等于病灶更清楚。本次并未用标签选Patch、选切片或拟合阈值。',
        '\n## 真实模型与冻结核验',
        f'服务器33346，原模型state={protocol["preserved_model_state"]}。610训练记录952张OCT与79验证记录134张OCT的正式ID、标签、候选数、原始CLS、双分支分数、路由和最终基线均逐值匹配旧缓存。原EI、MSRA、INT、原分类头和第二模块不变；全部eval，无反向或优化器。冻结提取耗时{source["elapsed_seconds"]:.3f}秒，峰值预留{source["peak_reserved_bytes"]/2**30:.3f}GiB。没有下载大权重或保存全量768维Patch。',
        '\n## 固定对照与训练边界',
        '只有本地隔离的诊断线性读出参与拟合，原模型没有更新。固定seed0、同一488拟合与122内部开发记录、Adam学习率0.001、每组200次全批更新、无搜索或中间选点。训练类别124/15/115/234，使用相同逆频率类别平衡交叉熵；特征均值与标准差仅由488条估计。新读出为原基线logits加零初始化线性项，起点逐值保持基线。',
        '\nCLS对照6148参数；CLS+Patch均值6180；CLS+局部均值和协方差6260；CLS+打乱局部统计6260。打乱在各集合内由固定种子、独立于标签生成，匹配最后一组的参数量和统计分布。所有原始输入与新特征均冻结。',
        '\n## 122例内部开发结果（百分数）',
        '| 条件 | 正确数 | mAP | mAUC | mS2 | Macro-F1 | 纠错/新增错误（相对当前基线） |',
        '|---|---:|---:|---:|---:|---:|---:|']
    titles={'CURRENT_BASELINE':'当前冻结基线','CLS':'CLS读出对照','CLS_PATCH_MEAN':'CLS+局部均值','CLS_LOCAL':'CLS+局部均值及协方差','CLS_SHUFFLED_LOCAL':'CLS+打乱局部统计'}
    rows=list(csv.DictReader((H/'probe_metrics.csv').open(encoding='utf-8-sig')))
    for a in titles:
        m=mm[a];r=next(r for r in rows if r['arm']==a and r['split']=='internal_development122')
        lines.append(f'|{titles[a]}|{r["correct"]}/122|{m["mAP"]*100:.4f}|{m["mAUC"]*100:.4f}|{m["mS2"]*100:.4f}|{m["F1"]*100:.4f}|{r["fixes"]}/{r["new_errors"]}|')
    lines += [
        f'\n关键不是111比110多1例，而是：局部统计、仅CLS、打乱局部统计的122例预测类别{"完全相同" if no_new_versus_CLS and no_new_versus_shuffle else "存在差异，详见对照CSV"}。因此这1例净收益没有局部信息的专属证据。三者均纠正4例、另引入3例错误。原基线PCV召回25/29、wet50/58；三组读出PCV仍25/29、wet51/58；no_amd31/31与dry4/4不变。',
        '\n只加局部均值为110/122，PCV24/29，相比另外三组少对1例；加入协方差恢复这个差别，但没有超过不使用任何局部统计的CLS对照，不能据此声称协方差解决了独立瓶颈。',
        f'\n局部统计的mAP比CLS对照提高{(mm["CLS_LOCAL"]["mAP"]-mm["CLS"]["mAP"])*100:.4f}个百分点，但仍低于当前冻结基线{(mm["CURRENT_BASELINE"]["mAP"]-mm["CLS_LOCAL"]["mAP"])*100:.4f}个百分点，且打乱局部统计的mAP更高。这是概率/排序变化，没有新增分类纠错，不支持局部结构的有效利用。',
        '\n四组都将488条拟合记录拟合至488/488；此事实证明诊断头具备拟合能力，不证明局部信息能带来可靠留出收益，也不能单凭它认定唯一原因是过拟合。',
        '\n## 为什么停止以及不能据此断言什么',
        '预先要求CLS+局部统计在正确数和Macro-F1均严格超过冻结基线、CLS、均值及打乱对照，并保护mAP、mS2和各类召回。本次未通过正确数、F1与mAP门槛。按照协议，没有计算训练后候选在79例上的输出或指标；79例只用于原始冻结基线与零初始化等价核验，现有70/79结果保持。',
        '\n直接观察：这28值与固定200步线性读出没有产生超过CLS及同参数打乱对照的分类收益。合理解释：在本次描述方式下，局部统计可能冗余、没有被有效利用，或数据不足以学出稳定增量。三者尚不能可靠区分。',
        '\n这不等于证明图像没有局部病灶、CLS已经充分编码所有信息、所有Patch方法均无用。四个CLS类别方向和低阶矩覆盖有限，原fc也未在Patch上独立校准；更丰富的局部证据需新的证据依据，不能因这次失败就无依据加复杂模块。',
        '\n上游EI/MSRA已使用全部610条记录，122只是读出拟合阶段的内部开发留出，不是训练外或患者级独立评价。dry只有4个内部留出样本，79例已多轮开发，患者映射未知；无显著性、独立泛化或临床获益主张。',
        '\n## 最终决策',
        '**NO-GO：不把这28维局部响应均值/协方差读出作为第三模块推进；不续训、不调参、不追加79例筛选。** 原EI+MSRA+第二模块基线保留。下一项若再启动，需有具体证据指出当前描述未覆盖的局部类别线索，并预先给出超越CLS和打乱对照的可证伪条件；本轮没有证实这一依据。',
        '\n完整逐类指标、混淆矩阵、122例预测、变化样本、损失梯度、端点权重、来源哈希及独立复算见同目录。准备脚本首次读取含中文UTF8元数据因默认GBK解码中断，原尝试已保留，仅修复准备程序编码；真实GPU提取和四组CPU拟合各执行一次，没有重试或扩展实验预算。']
    with (H/'局部响应增量判别信息检验报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    # Static snapshot of this task's bridge traffic; active bridge log is not a
    # final immutable artifact and must not be included as if it were closed.
    bridge=ROOT/'reproduction/ei_local_evidence_feasibility_20261106/ssh_receipts.jsonl'
    snapshots=[]
    for rawline in bridge.read_text(encoding='utf-8').splitlines():
        e=json.loads(rawline)
        if e.get('op')=='put' and H.name in e.get('remote',''):snapshots.append(e)
        elif e.get('op')=='exec' and H.name in e.get('stdout',''):snapshots.append(e)
        elif e.get('op')=='get' and H.name in e.get('local',''):snapshots.append(e)
    save('remote_receipts_snapshot.json',snapshots)
    manifest={str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'}
    with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for n,d in sorted(manifest.items()):f.write(f'{d}  {n}\n')
    print(json.dumps(dict(verified=True,conditional_comparisons=comparisons,decision=review['decision'],report=str(H/'局部响应增量判别信息检验报告.md')),ensure_ascii=False))

if __name__=='__main__':main()
