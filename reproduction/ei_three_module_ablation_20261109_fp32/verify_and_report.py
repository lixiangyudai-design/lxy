"""Independent CPU endpoint recomputation; never loads original images or models."""
from pathlib import Path
import sys,json,csv,hashlib,datetime,itertools
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support,confusion_matrix
H=Path(__file__).resolve().parent
D=H/'verified_download'
READ={}
CLASSES=['no_amd','dry_amd','pcv','wet_amd']
KEYS=['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']
def sha(p):
 v=hashlib.sha256(Path(p).read_bytes()).hexdigest();READ[str(p)]=v;return v
def jread(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def npread(p):
 sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def writecsv(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metric(z,y):
 a=np.asarray(z,dtype=np.float64);a-=a.max(1,keepdims=True);p=np.exp(a);p/=p.sum(1,keepdims=True);pred=p.argmax(1)
 cm=confusion_matrix(y,pred,labels=np.arange(4));pr,r,f,n=precision_recall_fscore_support(y,pred,labels=np.arange(4),average=None,zero_division=0)
 tp=np.diag(cm);tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;sp=tn/(cm.sum()-cm.sum(1));s2=np.divide(2*r*sp,r+sp,out=np.zeros(4),where=(r+sp)>0)
 ap=np.array([average_precision_score(y==c,p[:,c]) for c in range(4)]);auc=np.array([roc_auc_score(y==c,p[:,c]) for c in range(4)])
 return dict(mAP=float(ap.mean()),mAUC=float(auc.mean()),mS2=float(s2.mean()),Precision=float(pr.mean()),Recall=float(r.mean()),F1=float(f.mean()),accuracy=float((pred==y).mean()),correct=int((pred==y).sum()),N=len(y),cm=cm.tolist(),pr=pr,r=r,f=f,ap=ap,auc=auc,pred=pred,probs=p)
def main():
 done=jread(D/'completed.json');exit=jread(D/'pipeline_exit.json');frozen=jread(D/'frozen_backbone_check.json');gate=jread(D/'baseline_reproduction.json');split=jread(H/'split_locked.json');protocol=jread(H/'protocol.json')
 assert done['state']=='completed' and exit['exit_code']==0 and done['total_new_updates']==200
 assert done['inputs_unchanged'] and done['CE32_checkpoint_and_internal_output_exact'] and frozen['before']==frozen['after'] and frozen['unchanged'] and gate['MSRA_on_all79_metadata_arrays_exact']
 results={};summary=[];classrows=[];maxdiff=0
 for tag in ['development79','internal122','fit488']:
  reference=None
  for bits in itertools.product([0,1],repeat=3):
   arm='M'+''.join(map(str,bits));npz=npread(D/(arm+'_'+tag+'.npz'));old=jread(D/(arm+'_'+tag+'.json'))
   ids=npz['ids'];y=npz['labels'];z=npz['logits'];assert z.shape==(len(y),4) and np.isfinite(z).all() and len(set(ids))==len(y)
   if reference is None:reference=(ids,y)
   else:assert np.array_equal(reference[0],ids) and np.array_equal(reference[1],y)
   if tag=='internal122':assert ids.tolist()==split['holdout_ids']
   if tag=='fit488':assert ids.tolist()==split['fit_ids']
   m=metric(z,y)
   for k in KEYS:
    diff=abs(m[k]-old['metrics'][k]);maxdiff=max(maxdiff,diff);assert diff<1e-12,(tag,arm,k,diff)
   assert m['correct']==old['correct'] and m['cm']==old['metrics']['confusion_matrix']
   results[(tag,arm)]=dict(m=m,ids=ids,labels=y,z=z)
   summary.append(dict(split=tag,arm=arm,MSRA=bits[0],robust_readout=bits[1],patch_max=bits[2],N=m['N'],correct=m['correct'],**{k:100*m[k] for k in KEYS},new_readout_updates=50*bits[2]))
   for c in range(4):classrows.append(dict(split=tag,arm=arm,class_name=CLASSES[c],N=int((y==c).sum()),AP=100*m['ap'][c],AUC=100*m['auc'][c],Precision=100*m['pr'][c],Recall=100*m['r'][c],F1=100*m['f'][c],confusion_row=json.dumps(m['cm'][c])))
 # Prevent split leakage and verify every saved readout is a fixed 50-update head.
 assert not set(results[('development79','M000')]['ids'])&set(split['fit_ids']+split['holdout_ids'])
 import torch
 for arm,d in done['arms'].items():
  assert d['updates']==(50 if arm[-1]=='1' else 0)
  if arm[-1]=='1':
   cp=D/d['checkpoint'];assert sha(cp)==d['sha256'];obj=torch.load(cp,map_location='cpu',weights_only=True)
   assert obj['step']==50 and obj['arm']==arm
   v=obj['state_dict'];assert len(v)==4 and sum(t.numel() for t in v.values())==6152 and all(torch.isfinite(t).all() for t in v.values())
 writecsv('八组完整指标_独立复算.csv',summary);writecsv('逐类别指标与混淆矩阵_独立复算.csv',classrows)
 edges=[];cases=[]
 for tag in ['development79','internal122']:
  for bit,name in enumerate(['MSRA','稳健分数读出','Patch最大响应读出']):
   for others in itertools.product([0,1],repeat=2):
    a=[0,0,0];j=0
    for q in range(3):
     if q!=bit:a[q]=others[j];j+=1
    b=a.copy();b[bit]=1;aa='M'+''.join(map(str,a));bb='M'+''.join(map(str,b))
    x=results[(tag,aa)];y=results[(tag,bb)];truth=x['labels'];ca=x['m']['pred']==truth;cb=y['m']['pred']==truth;fixed=~ca&cb;new=ca&~cb
    edges.append(dict(split=tag,module=name,without=aa,with_module=bb,N=len(truth),correct_without=x['m']['correct'],correct_with=y['m']['correct'],fixed=int(fixed.sum()),new_errors=int(new.sum()),changed=int((x['m']['pred']!=y['m']['pred']).sum()),**{k+'_pp':100*(y['m'][k]-x['m'][k]) for k in KEYS},**{CLASSES[c]+'_recall_pp':100*(y['m']['r'][c]-x['m']['r'][c]) for c in range(4)}))
    for i in np.flatnonzero(x['m']['pred']!=y['m']['pred']):cases.append(dict(split=tag,module=name,without=aa,with_module=bb,id=str(x['ids'][i]),true_class=CLASSES[truth[i]],pred_without=CLASSES[x['m']['pred'][i]],pred_with=CLASSES[y['m']['pred'][i]],fixed=bool(fixed[i]),new_error=bool(new[i])))
 writecsv('模块条件贡献与纠错取舍.csv',edges)
 if cases:writecsv('模块开关逐样本变化.csv',cases)
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
 names={'M000':'共同底座','M100':'仅MSRA','M010':'仅稳健读出','M001':'仅Patch读出','M110':'MSRA+稳健读出','M101':'MSRA+Patch读出','M011':'稳健+Patch读出','M111':'三个模块完整'}
 rows=['# 三模块八组消融实验报告','',f'完成核验时间：{now}。','', '## Material Passport','', '对象：现有EI分阶段冻结体系的8组完整开关消融。M1=MSRA，M2=中心化OCT分数中位数修正，M3=Patch逐类最大响应补充读出。新训练为4个6152参数读出头，各50步，共200步。未进行参数扫描、额外种子或Test评价。','', '## 实验比较的准确含义','', '全部8组共同使用同一冻结EI原权重、原INT、第二阶段全部OCT候选、原CLS均值、原分类头和原路由。M1关闭时，直接跳过已有MSRA调用，自然重新计算所有后续特征和路由；不是重用带MSRA的特征。M2关闭只取消稳健修正，多OCT均值保留。M3关闭则没有补充读出；开启时分别从零训练同参数头，避免将完整头直接硬移到另一特征分布。','', '本实验是固定阶段组件消融并对读出重新拟合，不是8组从头训练且总成本完全匹配的端到端消融。MSRA开启组继承历史147步任务适配权重，其原有预算没有被隐藏；新训练阶段不更新MSRA。','', '## 79例开发验证结果','', '|组别|M1|M2|M3|mAP|mAUC|mS2|Macro P|Macro R|Macro F1|Accuracy|正确数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for arm in ['M000','M100','M010','M001','M110','M101','M011','M111']:
  m=results[('development79',arm)]['m'];rows.append('|'+names[arm]+'|'+ '|'.join(list(arm[1:])+[f'{100*m[k]:.4f}' for k in KEYS]+[f"{m['correct']}/{m['N']}"])+'|')
 rows+=['','## 完整模型逐项移除的条件贡献','', '下列数值是当前冻结体系和固定读出预算下的条件效应，不保证模块在所有搭配下均有相同收益。']
 for name,without in [('MSRA','M011'),('稳健分数读出','M101'),('Patch最大响应读出','M110')]:
  e=next(e for e in edges if e['split']=='development79' and e['without']==without and e['with_module']=='M111')
  rows+=['',f"- 保留其他两个模块，加入{name}：正确数{e['correct_without']}→{e['correct_with']}，纠正{e['fixed']}例、新增{e['new_errors']}例；mAP {e['mAP_pp']:+.4f}个百分点，mAUC {e['mAUC_pp']:+.4f}，Macro-F1 {e['F1_pp']:+.4f}。"]
 rows+=['','完整12条模块开关边和逐样本变化另见CSV，应同时披露类别召回变化；不能只选对模块有利的上下文。','','## 122例内部读出开发结果','', '|组别|mAP|mAUC|mS2|Macro F1|Accuracy|正确数|','|---|---:|---:|---:|---:|---:|---:|']
 for arm in ['M000','M100','M010','M001','M110','M101','M011','M111']:
  m=results[('internal122',arm)]['m'];rows.append('|'+names[arm]+'|'+'|'.join([f'{100*m[k]:.4f}' for k in ['mAP','mAUC','mS2','F1','accuracy']]+[f"{m['correct']}/{m['N']}"])+'|')
 rows+=['','122例是原610条记录内的读出留出，只有第三读出未使用它们更新；上游EI/MSRA接触过这些记录，不能称为完整链路OOF。它与79例分表报告，不拼接分母、不用来证明独立泛化。','','## 协议与数值核验','', '- 原MSRA开启条件下79例全部缓存字段逐值复现，原参数与缓冲区前后状态哈希一致。','- 完整M111重新训练的读出权重与历史CE32四张量逐值一致，122例输出亦逐值一致。','- 训练只使用固定488条；固定50个batch32，1600次样本呈现，Adam lr0.001、wd0、0.5倍逆类别数加权CE。只用最终第50步，不选中间最好点。','- 每个开启M3的组均为6152参数、同初始化、同采样顺序；总200次更新。全部79、122、488指标由原始logits在本地CPU独立重算，AP/AUC用Softmax概率、PRF用Macro。',f'- 独立复算与远端指标最大绝对差：{maxdiff:.3g}。','- 新M1关闭Patch缓存保持实际FP32输出，不执行量化，保存于独立RAM缓存目录，预测和权重持久化在项目目录。','','## 失败记录和执行范围','', '首次启动命令错误地解析venv解释器符号链接，实际调用了系统Python；cv2导入失败，发生于模型和数据读取之前，零训练更新。原失败目录ei_three_module_ablation_20261109完整保留。随后venv_fixed目录已通过79例复现，但FP16存储不满足逐值等价，严格检查阻止其继续；同样零训练更新。当前fp32目录改为精确FP32 RAM缓存，保持模型、划分、损失和预算不变；未放宽精度标准、安装依赖或修改历史项目。','','## 可支持和不能支持的结论','', '这张8组表能检验当前分阶段系统中各模块的条件贡献和取舍；如果某模块不增加正确数，只改善排序，应如实报告。即使模块在表中有收益，也不能由此认定其独立原创、病灶定位能力、临床有效或统计显著。','', '患者、双眼及重复检查映射仍缺失；79例反复用于开发；dry原训练唯一记录19条，当前读出拟合15条、内部留出4条。没有新增独立评价证据，也不能将重新选择模块后的79例当作未见测试。','', '论文还需另行区分模块结构归因（例如同参数CLS/mean读出）、阶段训练策略与整链路独立评价。本轮未追加这些实验。全部开关与端点完成后停止，服务器保持开启。']
 with (H/'三模块八组消融实验报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(rows)+'\n')
 save('independent_verification.json',dict(state='PASS',N_arms=8,N_splits=3,prediction_arrays=24,max_metric_absolute_difference=maxdiff,all_ID_label_alignments=True,all_checkpoint_parameters_finite=True,total_new_updates=200,no_Test=True,verified_time=now,read_inputs=READ))
 for name,content in [('review_final_1_sources.json',dict(status='PASS',basis='24 endpointNPZ independent CPU computation, checkpoint SHA/finiteness,79 exact and historicalCE32 exact gates')),('review_final_2_logic.json',dict(status='PASS',basis='Complete8 combinations and12 contextedges;79/122 separated; unchanged backbone; no claim end-to-end equal budget')),('review_final_3_unverified.json',dict(status='PASS_WITH_LIMITS',unknown=['Patient-level independence','Independent generalization','Three original mechanisms','Fully end-to-end equal-budget comparisons'],scope='No new experiments; report includes negative and class tradeoffs'))]:save(name,content)
 save('completion_status.json',dict(state='completed_and_independently_verified',completed=now,arms=8,total_new_updates=200,stopped=True,keep_server_on=True,automatic_next_experiment=False))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(H.rglob('*')):
   if p.is_file() and p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(H)).replace('\\','/')+'\n')
 print(json.dumps(dict(state='VERIFIED',maxdiff=maxdiff,report=str(H/'三模块八组消融实验报告.md'),key79={a:{k:results[('development79',a)]['m'][k] for k in ['correct','mAP','mAUC','mS2','F1']} for a in ['M000','M100','M010','M001','M110','M101','M011','M111']}),ensure_ascii=True))
if __name__=='__main__':main()
