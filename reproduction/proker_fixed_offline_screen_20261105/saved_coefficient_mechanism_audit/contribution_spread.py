"""Follow-up arithmetic check of signed cancellation, no fitted alternatives."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import torch
H=Path(__file__).resolve().parent;P=H.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ar(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def main():
 p=read(P/'protocol.json');files=[P/'kernel_solution.pt',P/'candidate_predictions.npz',H/'results.json',H/'79例相似度与分数边界.csv',Path(p['paths']['train_features']),Path(p['paths']['val_features']),Path(p['paths']['val_baseline'])];hashes={str(x):sha(x) for x in files}
 ck=torch.load(P/'kernel_solution.pt',map_location='cpu',weights_only=True);tr=ar(p['paths']['train_features']);va=ar(p['paths']['val_features']);vb=ar(p['paths']['val_baseline']);out=ar(P/'candidate_predictions.npz')
 g=ck['coefficients'].numpy();x=np.concatenate([tr['cfp'],tr['oct_mean']],1).astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True);q=np.concatenate([va['cfp'],va['oct_mean']],1).astype(float);q/=np.linalg.norm(q,axis=1,keepdims=True);k=np.exp(-ck['beta']*(1-q@x.T))
 y=va['labels'];old=out['baseline_logits'].argmax(1);new=out['candidate_logits'].argmax(1);errors=(old==y)&(new!=y);names=p['class_order'];rows=[]
 for i in range(79):
  truth=int(y[i]);wrong=int(np.argmax(np.where(np.arange(4)==truth,-np.inf,out['candidate_logits'][i])));v=ck['scale']*k[i]*(g[:,truth]-g[:,wrong]);mag=np.abs(v);net=float(v.sum());parts=[float(v[tr['labels']==z].sum()) for z in range(4)]
  assert abs(net-(out['correction_native_scale'][i,truth]-out['correction_native_scale'][i,wrong]))<2e-12
  rows.append(dict(id=str(va['ids'][i]),new_error=bool(errors[i]),true_class=names[truth],competitor=names[wrong],absolute_margin_contribution_ESS=float(mag.sum()**2/(mag@mag)),net_margin_correction=net,sum_absolute_per_support_contribution=float(mag.sum()),sum_absolute_group_contribution=float(sum(abs(z) for z in parts)),mean_median_source_logits_exact=bool(np.array_equal(vb['native_mean_logits'][i],vb['baseline_logits'][i]))))
 with (H/'逐支持贡献扩散与抵消.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 er=[r for r in rows if r['new_error']];v=dict(new_error_count=len(er),new_errors_mean_median_scores_identical=sum(r['mean_median_source_logits_exact'] for r in er),median_absolute_contribution_ESS=float(np.median([r['absolute_margin_contribution_ESS'] for r in rows])),new_errors_median_absolute_contribution_ESS=float(np.median([r['absolute_margin_contribution_ESS'] for r in er])),no_refit=True,no_new_configuration=True,source_hashes_unchanged=all(sha(f)==h for f,h in hashes.items()),inputs=hashes)
 assert v['source_hashes_unchanged'] and not torch.cuda.is_initialized()
 with (H/'contribution_spread.json').open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
 text=f'''# 补充：贡献扩散与正负抵消的解释边界

固定同一已拟合系数，对真类减当前最强错误类的边界修正按610条支持逐项分解。没有更换或拟合任何参数。

- 9例新增错误中，{v['new_errors_mean_median_scores_identical']}例的原均值与稳健读出四类分数逐值一致。因此两者的读出差异不能解释这5例退化；不能据此否定CLS几何与分类边界不一致的更一般问题。
- 按逐支持边界贡献绝对值计算的有效支持数(Σ|v|)²/Σv²，79例中位数{v['median_absolute_contribution_ESS']:.2f}/610，新增错误中位数{v['new_errors_median_absolute_contribution_ESS']:.2f}/610。这是固定解在该边界上的贡献扩散描述，不是独立病例数、参数自由度或新预测规则。
- 原始核权重的有效支持数约581/610，不等于上述有符号输出的贡献浓度，二者不能混用。
- 按训练标签分组后，某组贡献可能达几百，其他组反向抵消后净修正仅几分。它们是同一个残差解中的共同组成，不能将wet组负贡献直接解读为“因为wet有292例，所以数量导致误判”。删除或平衡支持后，全部系数会改变，本轮未做该实验。
- 在本组固定解中，核证据没有只集中于少数近邻；但扩散是否为退化根因仍需受控验证，本轮不追加该验证。

结论：保留直接数值机制——不受保护的修正越过原正确边界；不把相关性、扩散或类别数量冒充已确定根因。79例仍仅为开发分析。停止，不训练、不调参、不访问Test。
'''
 with (H/'贡献抵消与表示差异补充说明.md').open('x',encoding='utf-8') as f:f.write(text)
 with (H/'supplement_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for name in ['contribution_spread.py','逐支持贡献扩散与抵消.csv','contribution_spread.json','贡献抵消与表示差异补充说明.md']:f.write(sha(H/name)+'  '+str(H/name)+'\n')
  for name,hh in hashes.items():f.write(hh+'  '+name+'\n')
 print(json.dumps(v,ensure_ascii=True))
if __name__=='__main__':main()
