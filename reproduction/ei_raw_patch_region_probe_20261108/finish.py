"""Saved-output independent arithmetic verification and actual-result report."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,importlib.util,json
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parent.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 torch.set_num_threads(4);p=read(H/'protocol.json');source=read(H/'verified_download/completed.json');frozen=read(H/'verified_download/frozen_state.json');assert frozen['before']==frozen['after']==p['original_model_state']
 assert read(H/'verified_download/pipeline_exit.json')['exit_code']==0
 tr=arr(H/'verified_download/train_raw_regions.npz');output=arr(H/'train_outputs.npz');fit=output['fit_indices'];hold=output['holdout_indices'];ck=torch.load(H/'heads0200.pt',map_location='cpu',weights_only=True)
 assert ck['steps']==200 and ck['protocol_sha256']==sha(H/'protocol.json')
 assert sha(H/'verified_download/train_raw_regions.npz')==source['outputs']['train']['sha256']
 pair=arr(R/'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz');assert np.array_equal(pair['ids'],tr['ids'])
 cls=np.concatenate([pair['cfp'],pair['oct_mean']],1)
 raw=tr['raw_regions'];mean=np.repeat(raw.reshape(-1,2,4,768).astype(np.float64).mean(2,keepdims=True),4,2).reshape(-1,6144).astype(np.float32)
 rng=np.random.default_rng(20261108);perm=np.arange(610);perm[fit]=rng.permutation(fit);perm[hold]=rng.permutation(hold);assert np.array_equal(perm,output['permutation'])
 locals=dict(REGIONS=raw,GLOBAL_MEAN_REPEATED=mean,RECORD_SHUFFLED_REGIONS=raw[perm]);reconstruction={}
 with torch.no_grad():
  for name,d in locals.items():
   x=np.concatenate([cls,d],1).astype(np.float64);mu=x[fit].mean(0);sd=x[fit].std(0);sd=np.where(sd<1e-8,1.,sd)
   assert np.array_equal(mu,ck['norms'][name]['mean'].numpy()) and np.array_equal(sd,ck['norms'][name]['std'].numpy())
   x=((x-mu)/sd).astype(np.float32);st=ck['models'][name];assert sum(v.numel() for v in st.values())==30724
   z=torch.from_numpy(tr['baseline_logits'])+torch.nn.functional.linear(torch.from_numpy(x),st['weight'],st['bias']);assert np.array_equal(z.numpy(),output[name]);reconstruction[name]=True
 spec=importlib.util.spec_from_file_location('metric',R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 metrics=read(H/'full_metrics.json');refs=['CURRENT_BASELINE','PREVIOUS_CLS']+list(locals)
 for split,ix in [('fit488',fit),('internal122',hold)]:
  for name in refs:
   m=mod.evaluate(output[name][ix],tr['labels'][ix])['metrics']['softmax']
   for k in m:assert np.array_equal(np.asarray(m[k]),np.asarray(metrics[split][name][k])),(name,k)
 gate=read(H/'gate.json');m=metrics['internal122'];comp=[k for k in refs if k!='REGIONS'];correct={k:int((output[k][hold].argmax(1)==tr['labels'][hold]).sum()) for k in refs}
 checks=dict(correct_above_all=all(correct['REGIONS']>correct[k] for k in comp),F1_above_all=all(m['REGIONS']['F1']>m[k]['F1'] for k in comp),mAP_protected=m['REGIONS']['mAP']>=m['CURRENT_BASELINE']['mAP'],mS2_protected=m['REGIONS']['mS2']>=m['CURRENT_BASELINE']['mS2'],all_recalls_protected=all(a>=b for a,b in zip(m['REGIONS']['recall'],m['CURRENT_BASELINE']['recall'])))
 assert checks==gate['checks'] and all(checks.values())==gate['passed'] and correct==gate['correct_counts']
 if not gate['passed']:assert not (H/'dev79_outputs.npz').exists()
 comparisons=[];cases=[]
 for ref in comp:
  a=output['REGIONS'][hold].argmax(1);b=output[ref][hold].argmax(1);y=tr['labels'][hold];comparisons.append(dict(reference=ref,changed=int((a!=b).sum()),fixes=int(((a==y)&(b!=y)).sum()),new_errors=int(((a!=y)&(b==y)).sum())))
 for i in hold:
  if any(int(output[k][i].argmax())!=int(output['CURRENT_BASELINE'][i].argmax()) for k in refs):
   row=dict(record_id=str(tr['ids'][i]),true_class=mod.CLASS_NAMES[int(tr['labels'][i])],OCT_count=int(tr['counts'][i]))
   for k in refs:row[k]=mod.CLASS_NAMES[int(output[k][i].argmax())]
   cases.append(row)
 with (H/'sample_changes.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
 stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
 save('independent_review.json',dict(time=stamp,source='PASS:exact baseline/CLS/frozenstate/source cache',logic='PASS:reusedCLS,fit-only normalization,permutation,allnew endpoint logits and metrics independently reconstructed',unsupported='PASS:no clinical feature,patientindependence,significance or novelmodule claim',reconstruction=reconstruction,comparisons=comparisons,gate=gate,original_model_updates=0,verification_fits=0,Test=False))
 labels={'CURRENT_BASELINE':'当前冻结基线','PREVIOUS_CLS':'已有CLS读出','REGIONS':'原始Patch四分区','GLOBAL_MEAN_REPEATED':'同图全局均值重复','RECORD_SHUFFLED_REGIONS':'打乱记录对应关系'}
 text=['# 原始768维Patch分区读出对照',f'\n完成时间：{stamp}。本轮固定三组诊断读出各200次CPU更新，原EI及两个既有模块不更新；已有CLS端点复用。',
 '\n## 实际新增读出的信息',
 '直接从第二阶段最终归一化后1024个Patch取2×2四分区均值，每区768维，排除CLS、register和INT。两模态共6144个局部值，拼接1536维CLS，零初始化线性诊断头30724参数。没有用旧CLS分类头投影Patch，没有增加病灶标签。四分区仍是压缩，不等于完整Patch读出。CFP/OCT分别分区后拼接，不假设跨模态像素配准或临床解剖分区。',
 '\n同图全局均值重复4次对照保留全局Patch描述、移除区间差异；记录打乱对照保留局部特征分布和参数量、破坏样本对应关系。重复均值有更低有效输入秩，不能声称三组函数容量完全相同；记录打乱对照用于补充排查仅增参数带来的收益。',
 '\n沿用488拟合/122内部开发、类别平衡CE、Adam学习率0.001、seed0、各200次全批更新，训练内标准化，无中途最优选点、无参数搜索。',
 f'\n冻结提取实测{source["elapsed_seconds"]:.3f}秒，峰值预留{source["peak_reserved_bytes"]/2**30:.3f}GiB。610训练与79验证的ID、标签、候选数、CLS、原分支/路由/最终分数逐值复现；原始参数/缓冲区state{frozen["before"]}前后不变。',
 '\n## 122例内部开发结果',
 '| 条件 | 正确数 | mAP% | mAUC% | mS2% | Macro-F1% |', '|---|---:|---:|---:|---:|---:|']
 for k,label in labels.items():
  mm=m[k];text.append(f'|{label}|{correct[k]}/122|{mm["mAP"]*100:.4f}|{mm["mAUC"]*100:.4f}|{mm["mS2"]*100:.4f}|{mm["F1"]*100:.4f}|')
 text+=['\n## 原始分区相对对照的取舍']
 for c in comparisons:text.append(f'- 相对{labels[c["reference"]]}：类别变化{c["changed"]}例，纠错{c["fixes"]}例，新增错误{c["new_errors"]}例。')
 text+=['\n逐类召回no_amd/dry/PCV/wet：']
 for k,label in labels.items():text.append('- '+label+'：'+' / '.join(f'{v*100:.4f}%' for v in m[k]['recall']))
 text+=['\n## 判定',str(gate['checks'])]
 if not gate['passed']:text+=['\n**NO-GO：这套原始768维四分区均值＋固定线性读出没有通过增量信息筛查。** 不评价训练后候选79例结果，原70/79基线保留，不续训、不换种子、不追加网格或结构。']
 else:text+=['\n内部开发门槛通过；79例固定端点结果见full_metrics.json。仍需按开发数据边界评估，不能宣称独立泛化或创新成立。']
 text+=['\n本次只检验原始特征四分区均值和特定诊断读出。失败不证明原始Patch完全没有疾病信息；成功也不能证明分区对应临床病灶。原模型处理过空间信息，不能把局部读出的变化解释为修复了已证实的空间信息丢失。',
 '\n上游模型使用过全部610记录，122不是完整训练外预测或患者级独立数据，dry内部留出仅4条。79例也已经多轮开发；没有统计显著性、独立泛化或临床有效结论。',
 '\n来源、逻辑、未证实信息由当前主智能体串行自审，原模型未训练，未访问Test。服务器保持开启。所有原文件保留。']
 with (H/'原始Patch读出对照报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text)+'\n')
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for pth in sorted(H.rglob('*')):
   if pth.is_file() and pth.name!='SHA256SUMS.txt':f.write(f'{sha(pth)}  {pth.relative_to(H)}\n')
 print(json.dumps(dict(verified=True,correct=correct,comparisons=comparisons,gate=gate['passed'])))
if __name__=='__main__':main()
