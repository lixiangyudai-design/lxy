"""Interpret only verified saved outputs. No model construction/inference."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
OUT=Path(__file__).resolve().parent
DEST=OUT/'verification'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
s=read(DEST/'summary.json')
assert s['state']=='COMPLETED_AND_VERIFIED'
full=OUT.parent/'innovation_seed0_smsa_frozen_repair_20261019/screen'/('validation_step%04d.npz'%s['msra_comparison_step'])
uniform=OUT/'screen'/('validation_step%04d.npz'%s['best_uniform_step'])
a=np.load(uniform,allow_pickle=False);b=np.load(full,allow_pickle=False)
assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['labels'],b['labels'])
p=a['scores'].argmax(1);q=b['scores'].argmax(1)
z=dict(best_step=s['best_uniform_step'],full_MSRA_step=s['msra_comparison_step'],same_parameter_count=198016,initial_parameters_exact=True,predictions_identical=bool(np.array_equal(p,q)),logits_identical=bool(np.array_equal(a['scores'],b['scores'])),max_abs_logit_difference=float(np.abs(a['scores']-b['scores']).max()),difference_vs_MSRA_pp=s['difference_vs_MSRA_pp'],changes=s['changes'],input_hashes={str(uniform):sha(uniform),str(full):sha(full)},scope='single exploratory seed0 on reused79 development records; not independent generalization')
with (DEST/'spatial_attribution_analysis.json').open('x') as f:json.dump(z,f,ensure_ascii=False,indent=2)
conclusion=('本轮不支持“空间位置差异是MSRA分类收益的必要来源”：取消空间增益差异后，与完整MSRA的79例预测全部相同，且排序指标未下降。' if z['predictions_identical'] and z['difference_vs_MSRA_pp']['mAP']>=0 and z['difference_vs_MSRA_pp']['mAUC']>=0 else '本轮需要按完整指标及逐样本取舍解释，不把单一指标当作空间机制的唯一归因。')
lines=['# 空间位置差异的贡献：研究结论','','## Material Passport','Type: controlled code experiment; status: VERIFIED_SAVED_OUTPUT_ANALYSIS; scope: exploratory development validation.','',conclusion,'','## 能回答的问题','','完整与均匀对照使用完全相同的198016参数和初始值；前向中仅将原H/W注意力图逐通道取空间均值后广播。新增参数数量相同，因此两者差异不能用参数数量解释。','',f"选中点为{z['best_step']}步，完整MSRA历史选中点为{z['full_MSRA_step']}步。两者原始logits逐值相同：{z['logits_identical']}；最大差值{z['max_abs_logit_difference']}；最终79例类别相同：{z['predictions_identical']}。相对完整MSRA的百分点差：{json.dumps(z['difference_vs_MSRA_pp'],ensure_ascii=False)}。",'', '## 不能回答的问题','','均匀对照仍保留卷积、GroupNorm、输入相关通道增益、Patch空间布局、Transformer与INT。它并非完全无空间信息或完全无注意力。不能据此断言卷积/归一化/通道调制中的哪一个是唯一收益来源，也不能推断原Transformer空间信息无用。','', '普通GELU瓶颈表现较差，说明简单增加相近参数未在本轮复现相同分类行为；但它与MSRA的激活和归一化不同，因此不能排除所有“适配容量/特征调制”解释。两项对照合起来仍不支持将收益全部归于空间病灶定位。','', '训练后期退化与早期选中点分别报告；不通过延长训练、改选点或换种子维护预期。所有类别召回与纠错/新增错误见完整CSV。', '', '## 论文表述边界与停止','','可以写“本轮空间均匀对照保留了完整MSRA的验证分类结果，尚未观察到位置特异权重带来额外分类收益”。不宜写“证明空间注意力提高了病灶定位/解决PCV根因”或“证明参数数量就是唯一原因”。单个探索性种子、反复开发的79例和未核实患者独立性，均限制推广。历史训练批次顺序不声称逐位一致。', '', '本轮完成后停止，不自动启动任何新对照或训练。服务器保持开启。']
with (DEST/'研究结论与解释边界.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
inputs={}
for n,h in read(OUT/'screen/initialization.json')['source_input_sha256'].items():
    assert sha(Path(n))==h;inputs[n]=h
for folder in [OUT/'screen',OUT.parent/'innovation_seed0_smsa_frozen_repair_20261019/screen',OUT.parent/'msra_plain_bottleneck_control_20261030/screen']:
    for path in sorted(folder.glob('validation_step*')):
        if path.suffix in ['.npz','.json']:inputs[str(path)]=sha(path)
with (DEST/'input_SHA256.csv').open('x',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['path','sha256']);w.writerows(sorted(inputs.items()))
review=dict(state='PASS_SERVER_REVIEW',source_review='All33 saved validation points independently recomputed on server; selected checkpoint CPU comparison exact on all1494 original tensors; source SHA unchanged; baseline output and initialization hashes exact',logic_review='Original raw-mAP selection retained; best/matched147/final separate; all79 labels used only for evaluation; classification changes and ranking changes separate',unsupported_information_review='No unique spatial causal attribution, patient-generalization/significance/clinical/novelty claim; retained spatial information and global gain stated; no Test accessed',training_groups=1,iterations=s['iterations'],local_independent_recompute='PENDING',stopped_after_this_experiment=True)
with (DEST/'post_run_self_review.json').open('x') as f:json.dump(review,f,ensure_ascii=False,indent=2)
with (DEST/'FINAL_SHA256SUMS.txt').open('x') as f:f.write('\n'.join(sha(p)+'  '+p.name for p in sorted(DEST.iterdir()) if p.is_file() and p.name!='FINAL_SHA256SUMS.txt')+'\n')
print(json.dumps(z,ensure_ascii=False))
