from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'reproduction/ei_module2_readout_matched_training_20261116'
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
inputs=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jread(p):
    inputs.append(dict(path=str(p),SHA256=sha(p)));return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def load(p,expected=None):
    h=sha(p)
    if expected:assert h==expected
    inputs.append(dict(path=str(p),SHA256=h))
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def cs(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def write(n,s):
    with (P/n).open('x',encoding='utf-8') as f:f.write(s)
def js(n,v):write(n,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def main():
    p=jread(OLD/'protocol_locked.json');ref=load(ROOT/p['reference_relative'],p['reference_SHA256']);y=ref['labels'];ids=ref['ids'];data={};metric={}
    for seed in [0,1,2]:
        root=OLD if seed==0 else ROOT/f'reproduction/ei_module2_readout_seed{seed}_20261117'
        jread(root/'production_replay_completed.json')
        for arm in ['S_SINGLE_READOUT','M_MEAN_READOUT']:
            r=jread(root/arm/'completed.json');d=load(root/arm/'heldout_step0200.npz',r['output_SHA256']);assert np.array_equal(d['ids'],ids) and np.array_equal(d['labels'],y)
            data[(seed,arm[0])]=d;metric[(seed,arm[0])]=evaluate(d['fused'],y)['metrics']['softmax']
    ap=ref['A_single'].argmax(1);bp=ref['B_mean'].argmax(1);ms=np.stack([data[(s,'M')]['fused'].argmax(1) for s in [0,1,2]])
    allrows=[];unstable=[];patterns=[]
    for i,rid in enumerate(ids):
        r=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(ref['counts'][i]),EI_pred=CLASS_NAMES[ap[i]],frozen_mean_pred=CLASS_NAMES[bp[i]],multi_prediction_stable=bool(len(set(ms[:,i]))==1),multi_correct_seeds=int((ms[:,i]==y[i]).sum()),corrected_vs_EI_seeds=int(((ap[i]!=y[i])&(ms[:,i]==y[i])).sum()),new_error_vs_EI_seeds=int(((ap[i]==y[i])&(ms[:,i]!=y[i])).sum()),corrected_vs_frozen_mean_seeds=int(((bp[i]!=y[i])&(ms[:,i]==y[i])).sum()),new_error_vs_frozen_mean_seeds=int(((bp[i]==y[i])&(ms[:,i]!=y[i])).sum()))
        competitor=int(np.where(np.arange(4)==y[i],-np.inf,ref['B_mean'][i]).argmax())
        r['fixed_competitor']=CLASS_NAMES[competitor]
        for seed in [0,1,2]:
            for arm in ['S','M']:
                d=data[(seed,arm)];z=d['fused'][i];r[f'{arm}{seed}_pred']=CLASS_NAMES[z.argmax()];r[f'{arm}{seed}_true_vs_fixed_competitor']=float(z[y[i]]-z[competitor]);r[f'{arm}{seed}_CFP_margin']=float(d['CFP'][i,y[i]]-d['CFP'][i,competitor]);r[f'{arm}{seed}_OCT_margin']=float(d['OCT'][i,y[i]]-d['OCT'][i,competitor]);r[f'{arm}{seed}_OCT_weight']=float(d['route'][i,1])
        allrows.append(r)
        if not r['multi_prediction_stable']:unstable.append(r)
        if r['corrected_vs_EI_seeds'] or r['new_error_vs_EI_seeds'] or r['corrected_vs_frozen_mean_seeds']:patterns.append(r)
    cs('全部122记录跨种子预测与边际.csv',allrows);cs('不稳定记录完整证据.csv',unstable);cs('全部收益与损害记录.csv',patterns)
    effects=[];algebra=[]
    for seed in [1,2]:
        a=data[(0,'M')];b=data[(seed,'M')];h0=np.stack([a['CFP'],a['OCT']],1).astype(float);h1=np.stack([b['CFP'],b['OCT']],1).astype(float);w0=a['route'].astype(float);w1=b['route'].astype(float)
        head=(h1-h0)*(w0+w1)[:,:,None]/2;route=((w1-w0)[:,:,None]*(h0+h1)/2).sum(1)
        v={(h,w):(hh*ww[:,:,None]).sum(1) for h,hh in [(0,h0),(1,h1)] for w,ww in [(0,w0),(1,w1)]}
        assert np.array_equal(v[(0,0)].argmax(1),a['fused'].argmax(1)) and np.array_equal(v[(1,1)].argmax(1),b['fused'].argmax(1))
        assert abs(head.sum(1)+route-v[(1,1)]+v[(0,0)]).max()<1e-12
        for row in unstable:
            i=ids.tolist().index(row['record_id']);c=y[i];j=CLASS_NAMES.index(row['fixed_competitor'])
            algebra.append(dict(from_seed=0,to_seed=seed,record_id=str(ids[i]),true_class=CLASS_NAMES[c],competitor=CLASS_NAMES[j],head_margin_change=float((head[i,:,c]-head[i,:,j]).sum()),route_margin_change=float(route[i,c]-route[i,j]),head_only_pred=CLASS_NAMES[v[(1,0)][i].argmax()],route_only_pred=CLASS_NAMES[v[(0,1)][i].argmax()],both_pred=CLASS_NAMES[v[(1,1)][i].argmax()],native_margin_change=float((b['fused'][i,c]-b['fused'][i,j])-(a['fused'][i,c]-a['fused'][i,j]))))
        for c,name in enumerate(CLASS_NAMES):effects.append(dict(from_seed=0,to_seed=seed,class_name=name,class_F1_change_pp=100*(metric[(seed,'M')]['class_F1'][c]-metric[(0,'M')]['class_F1'][c]),contribution_to_Macro_F1_change_pp=25*(metric[(seed,'M')]['class_F1'][c]-metric[(0,'M')]['class_F1'][c]),AP_change_pp=100*(metric[(seed,'M')]['class_AP'][c]-metric[(0,'M')]['class_AP'][c])))
    cs('不稳定边界的分类头与路由分解.csv',algebra);cs('类别F1对宏平均波动的精确贡献.csv',effects)
    stable_gain=[r for r in allrows if r['corrected_vs_EI_seeds']==3];stable_harm=[r for r in allrows if r['new_error_vs_EI_seeds']==3];stable_gain_B=[r for r in allrows if r['corrected_vs_frozen_mean_seeds']==3]
    js('数值核验.json',dict(N=122,stable_multi_predictions=122-len(unstable),unstable_records=len(unstable),stable_corrected_vs_EI=len(stable_gain),stable_new_errors_vs_EI=len(stable_harm),stable_corrected_vs_frozen_mean=len(stable_gain_B),model_forward_calls=0,training_steps=0,Test=False,no_rule_or_ensemble_fitted=True))
    case_table='|记录（完整组见CSV）|真类|种子0边际|种子1边际|种子2边际|\n|---|---|---:|---:|---:|\n'
    for r in unstable:case_table+=f"|{r['record_id'].split(',')[0]}|{r['true_class']}|{r['M0_true_vs_fixed_competitor']:.6f}|{r['M1_true_vs_fixed_competitor']:.6f}|{r['M2_true_vs_fixed_competitor']:.6f}|\n"
    report=f'''## Material Passport

- 任务：固定三个种子结果的逐记录稳定性及分数代数诊断。
- Verification Status: VERIFIED（保存数组与代数）；非历史训练因果重建。
- 不训练、不运行网络、不访问Test，不生成投票、集成或按ID回退规则。

# 模块二跨种子波动具体来自哪里

## 1. 结论

**多图模型并非122条记录全面不稳定，而是120条预测完全一致，只有两条边界记录改变了类别。** 这两条决定了103、101、102正确数的波动。它缩小了问题范围，却不能使之前未通过的完整筛选自动通过。

{case_table}

两者都是K=2；固定竞争类均wet。dry的4753-l在种子0/2纠正、种子1未纠正；PCV的4484-r仅种子0纠正。数值为真实类别减固定竞争类的原生融合logits，不是患者或病灶证据。

## 2. 哪些收益和损害稳定存在

相对原EI，有{len(stable_gain)}例三个种子都纠正，同时有{len(stable_harm)}例三个种子都新增错误。稳定纠正为PCV 4603-l、wet 5349-r；稳定损害为PCV 4583-l、wet 4296-l。后两例在冻结均值阶段已经变错，读出训练均未修复。

相对冻结均值，三个种子都纠正的记录仅1例：PCV 4666-r。其余额外纠错就是上述两条不稳定边界。三组都没有相对冻结均值新增错误，但这不等于没有相对原EI的损害。

因此，原EI到均值的固定取舍和后续适配的额外作用必须分开。不能把所有稳定纠错归因于适配训练，也不能只报告最好种子。

## 3. 为什么Macro-F1波动显得大

种子0到1的Macro-F1下降5.361214个百分点：其中dry类F1对宏平均的贡献约−4.464286个百分点，PCV约−0.528821，wet约−0.368108。dry只有4条，一条真假变化同时影响dry与wet的混淆矩阵，宏平均会明显移动。

三个多图种子的dry AP却完全相同：72.596154%。它说明分类边界可以跨过某条记录，而该类的样本排序保持不变。不能把F1变化直接理解为整个特征表示或排序整体改变，也不能把只有4条的类别结果解释成稳定临床能力。

## 4. 分类头与路由

在相同多图特征上，使用保存的两个分支分数和路由做固定端点置换，并以对称乘积展开分解边际变化，结果见`不稳定边界的分类头与路由分解.csv`。这是固定分数算术，没有训练新头、搜索权重或选择最优组合。主结论使用原生保存结果，代数仅解释对应边界；不据此称某个参数组为唯一根因。

## 5. 研究决策

不稳定已定位到两条靠近决策边界的记录；但mAP在三个种子中全部落后同预算单图适配，这个取舍并未因定位两例而消失。当前仍不具备稳定整体提升的证据。

**本版在这里收束：保留已完成的匹配对照与负结果，不再增加门控、损失、种子或训练步数来追这两条记录。** 不允许按记录ID或真实标签回退。没有新的训练外证据前，不将其确立为有效独立创新；这也不是对所有多OCT方法的普遍否定。

本轮不启动下一项实验。

## 6. 自审与局限

11项检查：不同来源分层（辛普森）；不外推患者（生态）；历史开发选择披露；全122保留不筛错例拟合（碰撞）；dry支持4（基础率）；不选最好种子（均值回归）；保留稳定损害（幸存者）；无额外搜索（多重探索）；原端点与规则固定（自由度）；代数不是因果；不由失败认定标注或图像有害（反向因果）。三个种子共享上游与评价记录，不构成三批独立泛化数据。
'''
    write('两条边界记录与收益稳定性审计报告.md',report)
    for r in inputs:assert sha(r['path'])==r['SHA256']
    cs('输入SHA256.csv',inputs);js('执行与完成状态.json',dict(state='COMPLETE_STOPPED',training_steps=0,model_forward_calls=0,Test=False,dev79=False,source_files_unchanged=True,new_rule_fitted=False,patient_independence='UNKNOWN',no_automatic_followup=True))
    files=sorted(f for f in P.iterdir() if f.is_file() and f.name!='SHA256SUMS.txt');write('SHA256SUMS.txt','\n'.join(f'{sha(f)}  {f.name}' for f in files)+'\n')
    print(json.dumps(dict(unstable=unstable,algebra=algebra,stable_gain=len(stable_gain),stable_harm=len(stable_harm),effects=effects),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
