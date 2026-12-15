"""All three predeclared seeds; saved output arithmetic only, no best seed."""
from pathlib import Path
import sys,csv,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def write(n,s):
    with (P/n).open('x',encoding='utf-8') as f:f.write(s)
def js(n,s):write(n,json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False))
def cs(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    seed0=ROOT/'reproduction/ei_module2_readout_matched_training_20261116';proto=read(seed0/'protocol_locked.json');ref=load(ROOT/proto['reference_relative']);y=ref['labels'];base=ref['A_single'].argmax(1)
    bm={k:evaluate(ref[k],y)['metrics']['softmax'] for k in ['A_single','B_mean']};results=[];classrows=[];changes=[];pairs=[];gates=[];sources=[];runtime=[]
    for seed in [0,1,2]:
        path=seed0 if seed==0 else ROOT/f'reproduction/ei_module2_readout_seed{seed}_20261117'
        p=read(path/'protocol_locked.json');assert p['seed']==seed and p['EI_checkpoint_SHA256']==proto['EI_checkpoint_SHA256'] and p['updates_each']==200
        proof=read(path/'production_replay_completed.json');assert proof['state']=='PASS_BOTH_FIXED_ENDPOINTS_FULL_EI_BITWISE'
        assert read(path/'step0_readout_equivalence.json')['status']=='PASS_BITWISE'
        job=read(path/'job_completed.json');runtime.append(dict(seed=seed,total_seconds=job['seconds'],seed0_reused=seed==0))
        data={};metric={}
        for arm in ['S_SINGLE_READOUT','M_MEAN_READOUT']:
            cp=read(path/arm/'completed.json');f=path/arm/'heldout_step0200.npz';assert sha(f)==cp['output_SHA256'] and cp['updates']==200
            assert sha(path/arm/'readouts_step0200.pt')==cp['checkpoint_SHA256']
            z=load(f);assert np.array_equal(z['ids'],ref['ids']) and np.array_equal(z['labels'],y)
            data[arm]=z;metric[arm]=m=evaluate(z['fused'],y)['metrics']['softmax'];pred=z['fused'].argmax(1)
            results.append(dict(seed=seed,arm=arm,N=len(y),correct=int((pred==y).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},corrected_vs_EI=int(((base!=y)&(pred==y)).sum()),new_errors_vs_EI=int(((base==y)&(pred!=y)).sum())))
            for c,name in enumerate(CLASS_NAMES):classrows.append(dict(seed=seed,arm=arm,class_name=name,N=m['class_support'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
            for i,rid in enumerate(ref['ids']):changes.append(dict(seed=seed,arm=arm,record_id=str(rid),true_class=CLASS_NAMES[y[i]],EI_pred=CLASS_NAMES[base[i]],prediction=CLASS_NAMES[pred[i]],corrected=bool(base[i]!=y[i] and pred[i]==y[i]),new_error=bool(base[i]==y[i] and pred[i]!=y[i]),logits=json.dumps(z['fused'][i].tolist())))
            sources.extend([dict(path=str(f),SHA256=sha(f),role='fixed200 output'),dict(path=str(path/arm/'readouts_step0200.pt'),SHA256=cp['checkpoint_SHA256'],role='fixed200 checkpoint')])
        assert np.array_equal(data['S_SINGLE_READOUT']['CFP'],data['M_MEAN_READOUT']['CFP'])
        s=metric['S_SINGLE_READOUT'];m=metric['M_MEAN_READOUT'];sp=data['S_SINGLE_READOUT']['fused'].argmax(1);mp=data['M_MEAN_READOUT']['fused'].argmax(1)
        pairs.append(dict(seed=seed,correct_delta=int((mp==y).sum()-(sp==y).sum()),corrected_vs_single=int(((sp!=y)&(mp==y)).sum()),new_errors_vs_single=int(((sp==y)&(mp!=y)).sum()),**{k+'_delta_pp':100*(m[k]-s[k]) for k in ['mAP','mAUC','F1','accuracy','mS2']}))
        g=dict(seed=seed,correct_above_EI_and_single=int((mp==y).sum())>max(int((base==y).sum()),int((sp==y).sum())),F1_above_EI_and_single=m['F1']>max(bm['A_single']['F1'],s['F1']),mAP_not_below_EI_frozen_mean_and_single=m['mAP']>=max(bm['A_single']['mAP'],bm['B_mean']['mAP'],s['mAP']),class_recall_not_below_EI=all(a>=b for a,b in zip(m['recall'],bm['A_single']['recall'])))
        g['original_gate_pass']=all(v for k,v in g.items() if k!='seed');gates.append(g)
    stats=[]
    for arm in ['S_SINGLE_READOUT','M_MEAN_READOUT']:
        for k in ['correct','mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
            v=[r[k] for r in results if r['arm']==arm];stats.append(dict(arm=arm,metric=k,n=3,mean=float(np.mean(v)),sample_SD=float(np.std(v,ddof=1)),min=float(min(v)),max=float(max(v)),scope='same upstream/same evaluation records, training randomness only; not independent data replicates'))
    cs('三个种子全部总体指标.csv',results);cs('三个种子全部逐类指标.csv',classrows);cs('逐记录纠错与新增错误.csv',changes);cs('多图相对单图的配对差值.csv',pairs);cs('描述性均值与标准差.csv',stats);cs('逐种子原筛选规则核对.csv',gates);cs('运行耗时.csv',runtime);cs('输入与检查点SHA256.csv',sources)
    tab='|种子|单图正确数|多图正确数|单图mAP|多图mAP|单图Macro-F1|多图Macro-F1|\n|---|---:|---:|---:|---:|---:|---:|\n'
    for seed in [0,1,2]:
        s=next(r for r in results if r['seed']==seed and r['arm']=='S_SINGLE_READOUT');m=next(r for r in results if r['seed']==seed and r['arm']=='M_MEAN_READOUT')
        tab+=f"|{seed}|{s['correct']}/122|{m['correct']}/122|{s['mAP']*100:.6f}%|{m['mAP']*100:.6f}%|{s['F1']*100:.6f}%|{m['F1']*100:.6f}%|\n"
    direction=dict(correct_advantage_seeds=sum(r['correct_delta']>0 for r in pairs),F1_advantage_seeds=sum(r['F1_delta_pp']>0 for r in pairs),mAP_advantage_seeds=sum(r['mAP_delta_pp']>0 for r in pairs),original_gate_pass_seeds=sum(r['original_gate_pass'] for r in gates))
    report=f'''## Material Passport

- 任务：三个预先固定种子的同上游匹配读出稳定性复核。
- Verification Status: VERIFIED（保存数组、固定端点及原EI逐值重放）。
- 不独立评价新病例，不是患者级泛化或显著性检验。

# 模块二三个种子稳定性报告

## 1. 全部结果

原EI冻结参照101/122，mAP81.402789%，Macro-F1 77.112864%；冻结均值100/122，mAP81.484621%，Macro-F1 76.387164%。

{tab}

多图相对单图：正确数占优{direction['correct_advantage_seeds']}/3种子，Macro-F1占优{direction['F1_advantage_seeds']}/3，mAP占优{direction['mAP_advantage_seeds']}/3。按原先所有保护条件，完整通过{direction['original_gate_pass_seeds']}/3。种子0原未通过事实保留，没有据重复结果改写标准或选择最佳种子。

## 2. 固定条件和实际执行

种子0复用原结果，没有重训。只新增种子1和2；每个种子内共享200批随机增强特征、原随机anchor和同一正式936行平衡清单，共488条唯一拟合记录。两组只改变OCT的单图或全部候选CLS均值。两路原第二阶段分类头和原路由共9,226已有参数，新增参数0；各组各200次调用，SGD0.001、momentum0.95、weight_decay0.0001，原预热118与总调度5900；模型、损失、原detach和先验不变。MSRA、中位数、第三模块均未加入。

新增代码相对种子0只将Python/NumPy/Torch随机种子和DataLoader生成器改成协议变量，差异文件保留。编码器、INT和上游权重相同且冻结，没有重训上游。所有组均有step0对应原输出逐值一致，以及训练后小头放回原EI真实接口的全122条分数与路由逐值一致回执。两组CFP训练输入与头轨迹匹配，最终CFP分数一致。

没有中间选模、搜索、追加步数、追加种子或最佳种子筛选。每种子原筛选判定、逐类召回、全部122条取舍和总体七项指标均保留。均值和样本标准差仅描述这三个训练随机结果，不能将相同122记录重复三遍当成366个独立病例。

## 3. 解释与停止

是否具有可重复分类收益应看全部三个配对差值；排序收益不能由分类正确数替代。如果分类收益稳定而mAP持续不占优，应如实保留取舍，不能宣称全面提升，也不能继续追分。若方向不稳定，应停止扩展当前读出方案。

本轮仅检查同一冻结上游下的数据顺序、随机增强与小头训练变化，不覆盖骨干训练随机性、数据划分随机性或患者独立性。122为历史多次开发数据，dry仅4条；既有Test本轮未访问。后续独立评价仍需另行安排，原seed0保护未通过不会被三种子均值自动变成通过。

11项解释自审覆盖：不同种子配对不混淆（辛普森）；不推断患者（生态）；开发选择披露；不筛已知正确样本（碰撞）；类别支持披露（基础率）；不挑高分（均值回归）；全部固定种子（幸存者）；无额外搜索（多重探索）；端点预固定（自由度）；不将稳定性当因果或泛化；不从失败反推程序错误（反向因果）。

本轮完成后停止，不自动执行下一方案。
'''
    write('三个种子匹配对照稳定性报告.md',report);js('完成与自审.json',dict(state='COMPLETE_ALL3_SEEDS_STOPPED',directions=direction,seed0_retrained=False,new_seeds=[1,2],Test=False,no_best_seed_selection=True,patient_independence='UNKNOWN',no_independent_generalization_claim=True,no_automatic_followup=True))
    files=sorted(f for f in P.rglob('*') if f.is_file() and f.name!='SHA256SUMS.txt');write('SHA256SUMS.txt','\n'.join(f'{sha(f)}  {f.relative_to(P).as_posix()}' for f in files)+'\n')
    print(json.dumps(dict(results=results,pairs=pairs,directions=direction),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
