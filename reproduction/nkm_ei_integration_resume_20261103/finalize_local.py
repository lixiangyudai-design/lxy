"""Independent saved-array checks and serial main-agent audit; no model run."""
from pathlib import Path
import csv,hashlib,json,math,datetime,re
import numpy as np
O=Path(__file__).parent;V=O/'verified_download'
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipts=[json.loads(x) for x in (O/'ssh_receipts.jsonl').read_text(encoding='utf-8').splitlines()]
remote=next(r for r in reversed(receipts) if r.get('op')=='exec' and 'PROBE_PYTHON_EXITED' in r.get('stdout',''))
assert remote['exit_code']==0
remote_sha={Path(path).name:h for h,path in re.findall(r'([0-9a-f]{64})\s+([^\n]+)',remote['stdout'])}
assert all(sha(V/n)==h for n,h in remote_sha.items())
assert (V/'exit.txt').read_text().strip()=='0'
done=rd(V/'completed.json');assert done['state']=='completed' and done['training_updates']==0
with np.load(O.parent/'ei_ce_drift_component_diagnostic_20261101/baseline_reference.npz',allow_pickle=False) as z:ref={k:z[k] for k in z.files}
with np.load(V/'initialization_outputs.npz',allow_pickle=False) as z:out={k:z[k] for k in z.files}
with np.load(V/'current_val_CLS.npz',allow_pickle=False) as z:features={k:z[k] for k in z.files}
assert all(np.array_equal(out[k],ref[k]) for k in ['ids','labels','counts','single','mean'])
assert np.array_equal(out['nkm'],out['mean']) and len(set(out['ids']))==79
assert np.array_equal(features['ids'],out['ids']) and np.array_equal(features['labels'],out['labels'])
assert features['features'].shape==(134,768) and np.isfinite(features['features']).all()
assert np.array_equal(np.diff(features['offsets']),out['counts'])
gradient=list(csv.DictReader((V/'loss_gradient_statistics.csv').open(encoding='utf-8-sig')))
summaries=[]
for loss in dict.fromkeys(r['loss'] for r in gradient):
 rows=[r for r in gradient if r['loss']==loss];norms=[float(r['norm']) for r in rows if r['norm']]
 assert all(math.isfinite(x) for x in norms)
 summaries.append(dict(loss=loss,gradient_tensors_present=sum(r['present']=='True' for r in rows),nonzero_tensors=sum(x>0 for x in norms),aggregate_L2=math.sqrt(sum(x*x for x in norms))))
for loss in ['fusion_CE','route_NLL','first_0_CE','first_1_CE','second_0_CE']:
 assert next(r for r in summaries if r['loss']==loss)['gradient_tensors_present']==0
assert all(not r['norm'] or float(r['norm'])==0 for r in gradient if '.layers.0.' in r['parameter'])
assert all(float(r['norm'])>0 for r in gradient if r['loss']=='second_1_CE' and r['parameter'].endswith('layers.2.weight'))
with (O/'loss_gradient_summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
stamp=datetime.datetime.fromtimestamp(rd(V/'started.json')['unix']+done['elapsed_seconds'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()
audit=dict(state='PASSED_ZERO_TRAIN_EI_INTEGRATION',completion_time_Beijing=stamp,source_review='PASS: pinned original base, 2026-10-31 A_MSRA adapter, original source hashes, current features and downloaded output hashes verified',logic_review='PASS: all79 current single/mean/NKM exact; TRAIN-only autograd; original detach retained; no optimizer; zero initial hidden gradients expected',unsupported_claims_review='PASS: no training gain, independent generalization, novelty, native BF16 NKM or post-update hidden gradient claim',independent_local_numpy_checks='PASS',server_probe_exited=True,server_kept_on=True,training_updates=0,checked_records=79,current_CLS_shape=[134,768],readout_precision='Frozen BF16/SDPA backbone, FP32 NKM',next='STOP; training requires subsequent instruction')
(O/'completion_and_serial_review.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
cp=rd(O/'resume_protocol.json')['current_adapter_reference'];g=next(r for r in summaries if r['loss']=='second_1_CE')
text=f'''# NKM接入EI零训练核验报告

完成时间：{stamp}。结论：**零训练集成门槛通过；尚未证明收益，不自动训练。**

## 核验对象与接口
本次使用原EI完整权重与2026-10-31 A_MSRA适配器（SHA256：`{cp['sha256']}`），重新提取当前权重的逐图CLS。未将10月25日旧CLS当作当前特征。NKM固定为768维、2个可逆块、隐藏宽度128，共395264个参数。本次只通过独立入口的临时钩子替换第二阶段OCT聚合读出，保留原INT、CFP、MSRA、分类头、路由及梯度截断。退出时钩子移除。

## 直接观察到的结果
- 79例ID、标签、候选计数、原单图与均值池化logits全部逐值复现当前历史参考。
- NKM初始化与均值池化的最终logits最大绝对差为0，预测类别一致，仍为既有69/79正确。这是初始化等价性，不是新增纠错或性能提升。
- 当前逐图CLS为134×768：42条单图、37条多图。单图保持严格恒等；CFP分支、INT投影及原路由均与均值读出对照一致。
- 原EI参数、缓冲及NKM参数前后哈希不变，所有参数的.grad均为None，模型始终eval。使用autograd.grad进行诊断求导，没有创建优化器或更新参数。

## 任务损失的实际梯度
只对真实训练集的一个含多OCT记录的batch8诊断，未对验证集反向求导。采用正式划分和确定性评估预处理，不等于已检查全部训练增强与全部批次。第二阶段OCT辅助CE的NKM梯度总L2范数为{g['aggregate_L2']:.10g}，4个末层权重张量梯度有限且非零；初始隐藏层梯度为0，符合末层零初始化，不作为失败。

最终融合CE、路由监督、第一阶段辅助CE及CFP第二阶段辅助CE均没有通向NKM的梯度。配置总损失可通过第二阶段OCT辅助CE优化NKM（该项权重1）。这与原代码的detach设计一致，没有为获得梯度删除原边界。因此，本轮仅证实池化器能从现有OCT任务损失获得起始学习信号，不能声称它直接受最终融合分类目标优化，也未实测更新后隐藏层梯度。

## 精度与资源
原骨干使用BF16与SDPA，NKM显式关闭autocast并以FP32聚合，不宣称原生BF16可逆数值核验通过。服务器核心探针耗时{done['elapsed_seconds']:.3f}秒，峰值预留显存{done['peak_reserved_bytes']/1024**3:.3f}GiB，仅代表本次预检。exit=0、训练Python已退出；结束后GPU为1MiB、0%利用率。服务器保持开启，未访问Test、未训练、未追加其他模块。

## 可复核证据与限制
`verified_download/initialization_outputs.npz`保存当前原单图、均值、NKM初始化输出；`current_val_CLS.npz`保存本轮当前CLS；`loss_gradient_statistics.csv`逐项保存各损失各参数梯度；`input_hashes.json`、`completed.json`保存来源与不可变性。下载的NPZ及梯度CSV已对照服务器SHA核验，并以NumPy独立复核ID、标签及数组等价性。`loss_gradient_summary.csv`提供汇总。

主智能体依次完成信源、逻辑和未证实信息三级串行自审，见`completion_and_serial_review.json`。没有使用子智能体。单一训练批次的梯度通过不保证学习稳定、超过均值池化或具备原创性；79例是反复使用的开发验证集，不能作为独立泛化证明。

## 下一步判断
接口与起始梯度已经具备进入单组受控训练设计评审的条件。若继续，应以当前均值池化为主要对照，冻结原EI，仅训练NKM，并明确实际学习目标是OCT辅助分类；训练预算、端点评价和类别保护条件需在开跑前固定。本轮到此停止，未启动训练。
'''
(O/'NKM接入EI零训练核验报告.md').write_text(text,encoding='utf-8')
files=[p for p in O.rglob('*') if p.is_file() and p.name not in ['SHA256SUMS.txt','ssh_receipts.jsonl']]
(O/'SHA256SUMS.txt').write_text('\n'.join(sha(p)+'  '+str(p.relative_to(O)) for p in sorted(files))+'\n',encoding='utf-8')
print('LOCAL_REVIEW_PASS',stamp);print(summaries)
