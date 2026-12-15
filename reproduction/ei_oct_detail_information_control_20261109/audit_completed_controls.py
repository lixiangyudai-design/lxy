"""Read saved arrays and heads only. No optimizer, backward, model/GPU inference."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json, csv, hashlib, importlib.util, time
from datetime import datetime, timezone, timedelta
import numpy as np
import torch
from torch.nn import functional as F

H = Path(__file__).resolve().parent
READ = {}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):
    READ[str(p)] = sha(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))
def arrays(p):
    READ[str(p)] = sha(p)
    with np.load(p, allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}
def save(name, x):
    with (H/name).open('x', encoding='utf-8') as f: json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name, rows):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def text(name, s):
    with (H/name).open('x',encoding='utf-8') as f:f.write(s)

start=time.monotonic();torch.set_num_threads(4)
p=js(H/'protocol.json');done=js(H/'completed_fit.json');gate=js(H/'internal_gate.json')
assert not (H/'failed_fit.json').exists() and done['total_updates']==150 and not gate['passed']
for path,expected in done['inputs'].items():
    assert sha(Path(path))==expected,path
    READ[path]=expected
data=arrays(H/'verified_download/train_features.npz');out=arrays(H/'train_control_outputs.npz')
split=js(H/'split_locked.json');pins=js(H/'training_source_pins_v2.json')
for name,expected in pins.items(): assert sha(H/name)==expected,name
assert np.array_equal(data['ids'],out['ids']) and np.array_equal(data['labels'],out['labels'])
assert np.array_equal(data['baseline_logits'],out['FROZEN_BASELINE'])
fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
assert np.array_equal(fit,out['fit_indices']) and np.array_equal(hold,out['holdout_indices'])
assert len(set(out['ids']))==610 and not set(fit)&set(hold)
schedule=js(H/'fixed_batch_schedule.json')
assert len(schedule['batches'])==200 and all(set(b)<=set(fit) for b in schedule['batches'])
cp=H/'heads_step0050.pt';assert sha(cp)==done['source_checkpoint_sha256'];READ[str(cp)]=sha(cp)
state=torch.load(cp,map_location='cpu',weights_only=True)
glob=np.concatenate([data['global_CFP'],data['global_OCT']],1)
reconstructed={}
with torch.inference_mode():
    for arm in p['arms']:
        raw=np.concatenate([glob,np.zeros((610,768),np.float32) if arm=='GLOBAL_ONLY_PAD' else data[arm]],1).astype(np.float64)
        mu=raw[fit].mean(0);sd=raw[fit].std(0);sd=np.where(sd>=1e-8,sd,1.)
        assert np.array_equal(mu,state['normalization'][arm]['mean'].numpy())
        assert np.array_equal(sd,state['normalization'][arm]['std'].numpy())
        st=state['models'][arm]
        assert st['weight'].shape==(4,2304) and st['bias'].shape==(4,)
        assert all(torch.isfinite(t).all() for t in st.values())
        x=torch.from_numpy(((raw-mu)/sd).astype(np.float32))
        z=(torch.from_numpy(data['baseline_logits'])+F.linear(x,st['weight'],st['bias'])).numpy()
        assert np.array_equal(z,out[arm]),arm
        reconstructed[arm]=True
spec=importlib.util.spec_from_file_location('single_metrics',H/'single_label_metrics.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);READ[str(H/'single_label_metrics.py')]=sha(H/'single_label_metrics.py')
old=js(H/'full_metrics.json');computed={};rows=[];cases=[]
for tag,ix in [('fit488',fit),('internal122',hold)]:
    computed[tag]={};y=out['labels'][ix];bp=out['FROZEN_BASELINE'][ix].argmax(1)
    for arm in ['FROZEN_BASELINE']+p['arms']:
        m=mod.evaluate(out[arm][ix],y)['metrics']['softmax'];computed[tag][arm]=m
        for k,v in m.items(): assert np.allclose(np.asarray(v),np.asarray(old[tag][arm][k]),rtol=0,atol=1e-14),(tag,arm,k)
        pred=out[arm][ix].argmax(1)
        rows.append(dict(split=tag,arm=arm,correct=int((pred==y).sum()),N=len(ix),**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
    if tag=='internal122':
        ps={a:out[a][ix].argmax(1) for a in p['arms']}
        for j,pos in enumerate(ix):
            if any(ps[a][j]!=bp[j] for a in p['arms']):
                cases.append(dict(record_id=str(out['ids'][pos]),true_class=mod.CLASS_NAMES[y[j]],baseline=mod.CLASS_NAMES[bp[j]],
                    **{a:mod.CLASS_NAMES[ps[a][j]] for a in p['arms']},
                    source_fix=bool(bp[j]!=y[j] and ps['SOURCE_DETAIL'][j]==y[j]),
                    source_new_error=bool(bp[j]==y[j] and ps['SOURCE_DETAIL'][j]!=y[j])))
with (H/'training_loss.csv').open(encoding='utf-8-sig',newline='') as f:loss=list(csv.DictReader(f))
READ[str(H/'training_loss.csv')]=sha(H/'training_loss.csv')
for arm in p['arms']:
    r=[v for v in loss if v['arm']==arm]
    assert [int(v['step']) for v in r]==list(range(1,51))
    assert all(np.isfinite(float(v['half_weighted_CE'])) and float(v['gradient_norm'])>0 for v in r)
y=out['labels'][hold];b=out['FROZEN_BASELINE'][hold].argmax(1);s=out['SOURCE_DETAIL'][hold].argmax(1)
d=out['DEGRADED448_DETAIL'][hold].argmax(1);g=out['GLOBAL_ONLY_PAD'][hold].argmax(1)
m=computed['internal122'];checks={
 'correct_strictly_above_all':all((s==y).sum()>(out[a][hold].argmax(1)==y).sum() for a in ['FROZEN_BASELINE','GLOBAL_ONLY_PAD','DEGRADED448_DETAIL']),
 'MacroF1_strictly_above_all':all(m['SOURCE_DETAIL']['F1']>m[a]['F1'] for a in ['FROZEN_BASELINE','GLOBAL_ONLY_PAD','DEGRADED448_DETAIL']),
 'mAP_protected':m['SOURCE_DETAIL']['mAP']>=m['FROZEN_BASELINE']['mAP']-1e-12,
 'mS2_protected':m['SOURCE_DETAIL']['mS2']>=m['FROZEN_BASELINE']['mS2']-1e-12,
 'all_recalls_protected':all(a>=bb-1e-12 for a,bb in zip(m['SOURCE_DETAIL']['recall'],m['FROZEN_BASELINE']['recall']))}
assert checks==gate['checks'] and not all(checks.values())
audit=dict(state='PASS',saved_head_reconstruction_bitwise=reconstructed,fit_only_normalization_recomputed=True,
 arrays_ID_label_alignment=True,all_metrics_recomputed_match=True,steps_each=50,total_steps=150,
 internal_gate_independently_recomputed=checks,source_vs_degraded_prediction_differences=int((s!=d).sum()),
 source_vs_global_prediction_differences=int((s!=g).sum()),source_correct_global_wrong=int(((s==y)&(g!=y)).sum()),
 global_correct_source_wrong=int(((g==y)&(s!=y)).sum()),source_vs_degraded_logits_max_abs=float(np.max(np.abs(out['SOURCE_DETAIL'][hold]-out['DEGRADED448_DETAIL'][hold]))),
 original_model_forward_calls=0,backward_calls=0,optimizer_updates=0,new79evaluation=False,Test=False)
save('independent_output_audit.json',audit);table('metrics_independently_recomputed.csv',rows);table('internal_changed_cases.csv',cases)
save('metrics_independently_recomputed.json',computed)
# Three serial reviews: sources, logic, then unsupported claims.
save('final_review_1_sources.json',dict(state='PASS',evidence='All completed-fit input hashes, exact saved-head reconstruction and metrics checked.',
    extraction='Raw exit1 and failed.json preserved; separate artifact audit qualifies completed outputs only. No GPU retry.',inputs=READ))
save('final_review_2_logic.json',dict(state='PASS',decision='NO-GO',gate=checks,
    evidence='Source and degraded have identical122 predictions; source adds no net correct count over baseline; global is one higher.',
    capacity='Global has6148 effective vs9220 nominal parameters; source-degraded is primary matched contrast.'))
save('final_review_3_unverified.json',dict(state='PASS',not_claimed=['native detail universally useless','proven overfitting root cause','independent OOF or patient-level generalization','clinical lesion localization','novel S2 reproduction'],
    limitations=['Upstream saw610training records;122 is new-head holdout only','dry holdout has4records','single fixed50step linear protocol only','feature differences do not prove useful new class information']))
now=datetime.now(timezone(timedelta(hours=8))).isoformat()
md='''# OCT原尺寸局部细节：固定三组对照审计

结论：**NO-GO，不进入79例开发集评价，不延长训练。** 本轮只能说这套固定局部读出未显示额外分类价值，不能说原尺寸细节在所有方法中都无用。

## 实际执行

固定EI＋MSRA＋第二稳健读出模块；原模型参数和缓冲区不更新。610条正式训练记录、952张OCT、4074对同位置局部视图（两种条件合计8148个），按图内平均、再按记录内原图平均生成描述符。A为CFP/OCT全局CLS加零填充；B增加原尺寸局部CLS；C增加先降到448再还原、同位置裁剪的CLS。没有根据标签选位置。

沿用488条新头拟合、122条新头内部留出，三组均为零初始化Linear(2304,4)，将输出加到冻结基线分数。seed0，每组50次更新，batch32，Adam0.001，0.5倍逆类别计数加权交叉熵；只用488条统计标准化，批次完全相同，合计150次CPU更新。全局对照名义9220参数、有效6148；局部两组均有效9220，因此B对C才是主要容量匹配对照。

## 内部122条结果（百分数）

|条件|正确数|mAP|mAUC|mS2|Macro Precision|Macro Recall|Macro F1|Accuracy|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
names={'FROZEN_BASELINE':'冻结两模块基线','GLOBAL_ONLY_PAD':'仅全局特征读出','SOURCE_DETAIL':'原尺寸局部细节','DEGRADED448_DETAIL':'448退化局部对照'}
for r in rows:
    if r['split']=='internal122':md+='|'+names[r['arm']]+'|'+str(r['correct'])+'/122|'+'|'.join(f'{r[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+'|\n'
md+='''
原尺寸组相对冻结基线纠正3例、新增3例错误，净增0例；全局对照纠正3例、新增2例，净增1例。原尺寸与448退化组的122条预测类别完全相同；其概率不同，原尺寸组mAP比退化组高0.2803个百分点，但仍比冻结基线低1.9004个百分点。原尺寸组比全局对照少正确1例，不能把纠错归因于原尺寸局部信息。

## 类别取舍与错误

|条件|no_amd召回|dry召回|PCV召回|wet召回|
|---|---:|---:|---:|---:|
'''
for a in names:md+='|'+names[a]+'|'+'|'.join(f'{100*v:.4f}' for v in m[a]['recall'])+'|\n'
md+='''
原尺寸组PCV从25/29到26/29，但wet从50/58到49/58；no_amd31/31、dry4/4不变。这抵消了总正确数收益，也违反逐类召回保护条件。所有发生改变的完整记录见internal_changed_cases.csv；全部610条各条件输出、逐样本纠错和混淆矩阵已保存，未只选择有利案例。

## 对机制的判断

1. **观察事实**：原尺寸与退化局部特征存在数值差异，但相同容量、相同预算下没有产生不同的内部留出预测。仅全局输入已经达到111例。
2. **合理解释**：这套裁剪CLS平均＋线性读出可能没有把原尺寸差异转化为超出全局CLS的分类证据；新增读出也会改坏原本正确的决策。
3. **不能确认**：不能区分细节本身缺乏类别信息、预训练编码器未有效表示细节、图内平均稀释证据、线性读出能力或训练协议限制。此次没有病灶标注，不能断言学到了或遗漏了具体病灶。
4. 拟合集三组达到487、487、488/488，而内部留出为111、110、110/122，存在明显拟合与留出差距；这与适配不稳定相容，但不能据此证明唯一根因是过拟合。上游已见过全部610条，拟合表现尤其不能当泛化证据。

## 完整性与异常保留

610条原始基线输出逐值复现，原模型状态哈希前后一致，先前76个视图CLS/Patch均值与快速路径逐值一致。全部4074对视图到952张图再到610条记录的平均由独立只读脚本精确重建；输入和输出SHA256核验通过。三个头的保存检查点在CPU无梯度重建610条分数逐值一致；完整指标、固定150次更新和接受门槛已独立复算。

提取程序在完成全部输出与冻结核验后，清理阶段引用已释放engine对象，原始退出码为1；failed.json、退出回执、原脚本和日志全部保留。独立核验确认输出完整且错误仅在完成后的清理阶段，未重跑GPU。原fit_three_controls.py未执行；v2仅改为明确接受上述已核验输出，不改配置、模型、损失或门槛。CPU训练正常完成。不能把整个提取流水线称为exit0成功。

## 成本、范围与停止

冻结特征提取260.0045秒，峰值预留3097493504字节（约2.885GiB）；三组CPU拟合合计6.2961秒。单个新头9220参数。没有新79例特征提取或候选评价，没有Test访问，没有修改原模型，没有追加训练或超参搜索。服务器保持开启。

122条仅对新读出头留出，不是完整链路折外预测；上游使用过610条。dry仅4条内部留出，患者身份映射UNKNOWN。79例反复开发的限制仍然存在，本轮没有使用其标签拟合或筛查新候选。

**最终决定**：保留当前两模块基线，停止本套原尺寸局部CLS读出路线。未通过正确数、Macro-F1优于全部对照、mAP保护和全部召回保护；只通过mS2保护。不自动改裁剪、加注意力、换损失或延长预算。此次证据尚不足以提出一个已验证的第三创新模块。
'''
md+='\n审计完成时间：'+now+'。\n'
text('OCT局部细节三组对照审计报告.md',md)
save('final_execution_log.json',dict(state='COMPLETED_SCREEN_FAILED',completed=now,elapsed_audit_seconds=time.monotonic()-start,
 input_files=READ,extraction_raw_exit=1,cleanup_failure_preserved=True,artifact_verification=True,CPU_fit_completed=True,
 gate_passed=False,extra_training=0,new79evaluation=False,Test=False,keep_server_on=True,next='STOP_WAIT_USER'))
for path,expected in READ.items():assert sha(Path(path))==expected,path
files=[v for v in H.iterdir() if v.is_file() and v.suffix not in ['.zip'] and v.name!='SHA256SUMS.txt']
text('SHA256SUMS.txt','\n'.join(f'{sha(v)}  {v.name}' for v in sorted(files))+ '\n' + '\n'.join(f'{h}  INPUT:{path}' for path,h in READ.items())+'\n')
print(json.dumps(audit,ensure_ascii=False))
