"""Evidence interpretation and small-artifact packaging, no new model execution."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from datetime import datetime
import csv,hashlib,json
import numpy as np
OUT=Path(__file__).resolve().parent;DEST=OUT/'verification'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):
    with p.open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def softmax(x):
    x=x.astype(np.float64);p=np.exp(x-x.max(1,keepdims=True));return p/p.sum(1,keepdims=True)


def main():
    s=read(DEST/'summary.json');assert s['state']=='COMPLETED_AND_VERIFIED'
    results={a:dict(np.load(OUT/a/'validation_step0147.npz',allow_pickle=False)) for a in s['arms']}
    c=results['C_INT'];b=results['B_SELF'];roll=dict(np.load(OUT/'C_INT/context_roll147.npz',allow_pickle=False))
    effect=dict(C_vs_B_single_logits_max_difference=float(np.abs(c['single']-b['single']).max()),
                C_vs_B_mean_logits_max_difference=float(np.abs(c['mean']-b['mean']).max()),
                C_vs_B_mean_probabilities_max_difference=float(np.abs(softmax(c['mean'])-softmax(b['mean'])).max()),
                context_roll_probabilities_max_difference=float(np.abs(softmax(c['mean'])-softmax(roll['mean'])).max()),
                predictions_identical_all_arms=all(np.array_equal(c['mean'].argmax(1),z['mean'].argmax(1)) for z in results.values()),
                classification_support=s['extra_INT_classification_support'])
    grad_summary=[]
    for arm in ['B_SELF','C_INT']:
        rows=read(OUT/arm/'training_gradient_probes.json')
        for step in [1,2,3,147]:
            r=[x for x in rows if x['step']==step]
            grad_summary.append(dict(arm=arm,step=step,tensors=len(r),nonzero_tensors=sum(x['gradient_norm']>0 for x in r),
               gate_first_layer_norm_sum=sum(x['gradient_norm'] for x in r if '.gate.0.' in x['parameter']),
               gate_last_layer_norm_sum=sum(x['gradient_norm'] for x in r if '.gate.2.' in x['parameter'])))
    save(DEST/'conditional_effect_analysis.json',dict(effect=effect,gradient_summary=grad_summary,gate_statistics=s['gate_statistics'],context_roll=s['context_roll']))
    p=softmax(c['mean']);q=softmax(roll['mean']);rows=[]
    for i,rid in enumerate(c['ids']):
        row=dict(record_id=str(rid),true_label=int(c['labels'][i]),original_prediction=int(p[i].argmax()),rolled_prediction=int(q[i].argmax()),
                 changed=bool(p[i].argmax()!=q[i].argmax()),max_probability_change=float(np.abs(p[i]-q[i]).max()))
        for k in range(4):row['original_p_'+str(k)]=float(p[i,k]);row['rolled_p_'+str(k)]=float(q[i,k])
        rows.append(row)
    with (DEST/'context_roll_per_sample.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    endpoint={r['arm']:r for r in s['rows'] if r['step']==147 and r['input']=='mean'}
    difference={k:endpoint['C_INT'][k]-endpoint['A_MSRA'][k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}
    cg=next(g for g in s['gate_statistics'] if g['arm']=='C_INT' and g['step']==147)
    lines=['# 本轮验证回答了什么','','## Material Passport','Type: controlled-study interpretation; status: VERIFIED_SAVED_OUTPUTS; scope: fixed147 exploratory screen.','',
      '**本轮没有验证出显式INT条件的额外分类收益。** 三组均69/79且79例预测逐项相同。新结构B/C相对原MSRA的均值mAP、mAUC均略降。','',
      'C相对A百分点差：'+json.dumps(difference,ensure_ascii=False),'',
      '## 不是接口未接通，也不能直接说完全没有学习','',
      f"C的213条验证图像/模态尺度权重均不再严格均匀，最大偏离0.25为{cg['max_deviation_from_uniform']:.10g}。各尺度均值为{cg['mean_weights']}。分阶段真实训练梯度见conditional_effect_analysis.json：首步学习率为0（原warmup），内部梯度启动存在延迟。",'',
      f"冻结后仅移位适配器条件，最终均值logits最大变化{s['context_roll']['max_abs_logits_difference']:.10g}，概率最大变化{effect['context_roll_probabilities_max_difference']:.10g}；预测、mAP及mAUC未变。由此可确认条件能传到分数，但不能确认这种变化提供了有用纠错。",'',
      '## 已确认事实与可能解释','',
      '事实：相同147批次和增强输入、同初始化的新结构条件对照，没有得到不同的正确分类；门控有输入相关微小变化；原MSRA本轮与历史单图及均值logits均逐值复现；原状态哈希未变。','',
      '可能解释：147步仅覆盖原日程的warmup阶段，控制器启动较慢；当前分支CLS已含INT信息，新增显式prompt可能冗余；冻结分类头/路由和原detach使适配器只受辅助损失优化，额外调制未必改变最终分类边界。以上竞争性解释尚未被本轮隔离，不能选一个写成唯一根因。','',
      f"移位诊断中有{s['context_roll']['same_label_context_pairs']}/79对仍属同一真实类别；它不是移除原INT，也不是对所有跨模态信息的消融。分数变化但分类不变，同样不能证明INT无用。",'',
      '## 决策','',
      '不将该版本列为已证实优于原MSRA的候选，不将其写成已验证的独立创新。本轮固定预算结束，不自动延长、改初始化、调学习率、换种子或追加结构。这个结论针对本轮147步开发筛选，不是宣称所有训练预算下该思路都无效。','',
      '后续若继续，首先应明确要区分“控制器尚未充分形成调制”还是“INT条件没有超出已有分支全局信息的价值”，再决定单一新验证；不能把这两种解释混为一谈。79例验证已反复开发，不承担独立泛化证明。']
    with (DEST/'研究判断与未获收益原因边界.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    times={a:dict(start=read(OUT/a/'started.json')['time'],end=read(OUT/a/'completed.json')['time'],
                  seconds=read(OUT/a/'exit.json')['elapsed_seconds']) for a in s['arms']}
    status=dict(state='COMPLETED_AND_SERVER_VERIFIED',time=s['completed_times']['C_INT'],total_updates=441,updates_each=147,
        fixed_endpoint=True,extra_INT_classification_support=False,no_test=True,server_remains_on=True,
        source_review='PASS',logic_review='PASS',unsupported_information_review='PASS',
        local_recompute='PENDING',times=times,source_report='verification/summary.json')
    save(OUT/'completion_status.json',status)
    save(OUT/'execution_log.json',dict(commands=['run_serial.py preflight','run_serial.py train','verify_results_v2.py','interpret_and_package.py'],
         original_runtime_Trainer_preserved=True,paired_batch_proof='A_MSRA/B_SELF/C_INT training_batch_trace.json',
         primary='fixed147 mean, no validation point selection',limits='single seed;147-step warmup-limited screen; reused79; no patient mapping',times=times,
         checkpoint='adapter-only, original base SHA and code required',GPU_after='1MiB 0percent (monitor receipt)',server_kept_on=True))
    with (DEST/'FINAL_SHA256SUMS.txt').open('x') as f:f.write('\n'.join(sha(p)+'  '+p.name for p in sorted(DEST.iterdir()) if p.is_file() and p.name!='FINAL_SHA256SUMS.txt')+'\n')
    paths=[]
    for p in OUT.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        if p.suffix in ['.py','.json','.csv','.md','.npz','.log','.txt'] or p.name=='endpoint147_adapter.pt':paths.append(p)
    assert all(p.stat().st_size<16*1024*1024 for p in paths)
    manifest=[];archive=OUT/'verified_trial_delivery.zip'
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for p in sorted(paths):
            name=p.relative_to(OUT).as_posix();data=p.read_bytes()
            manifest.append(dict(name=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)));z.writestr(name,data)
        z.writestr('download_manifest.json',json.dumps(manifest,indent=2))
    save(OUT/'delivery_receipt.json',dict(archive_sha256=sha(archive),files=len(manifest),bytes=archive.stat().st_size))
    print(json.dumps(dict(effect=effect,gradient_summary=grad_summary,receipt=read(OUT/'delivery_receipt.json'))))


if __name__=='__main__':main()
