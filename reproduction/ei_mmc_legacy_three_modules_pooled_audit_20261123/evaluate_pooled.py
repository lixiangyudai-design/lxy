"""Pooled retrospective fixed-score audit: original Test79 plus prelocked Dev40."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import cohen_kappa_score

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
P=H.parent/'ei_formal_Test_fixed8_20261116'
R=H.parent/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def outcsv(name,r):
 with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def outjson(name,r):
 with (H/name).open('x',encoding='utf-8') as f:json.dump(r,f,indent=2,ensure_ascii=False,allow_nan=False)
D=ROOT/'datasplit/mmc-amd_val/anno.txt'
p=read(H/'protocol.json');verify=read(H/'server_delivery.json')
assert sha(D)==p['dev79_SHA256']
for f,h in verify.items():assert sha(H/f)==h
receipt=read(H/'frozen_upstream/completed.json')
assert receipt['state']=='COMPLETE_DEV79_FROZEN_EXPORT' and receipt['all_frozen'] and receipt['training_updates']==0
assert not receipt['old_EI_Test_opened']
hist=read(P/'local_asset_manifest.json');d={}
for n,h in hist.items():
 n=n.replace(chr(92),'/')
 if n.startswith('bundles/') or n.endswith('.py') or n in ('source_pins.json','readout_preflight_passed.json'):
  assert sha(P/n)==h,n
  d[str(P/n)]=h
base_archive=P/'results/all8_predictions_with_labels.npz'
assert sha(base_archive)==p['original_test_archive_SHA256']
sys.path.insert(0,str(P))
from frozen_readout import infer,load_npz
from single_label_metrics import evaluate,CLASS_NAMES
assert tuple(p['class_order'])==CLASS_NAMES
qref=read(H.parent/'ei_current_three_module_factorial_batchfixed_20261116/protocol.json')
trainpath=R/'MSRA_ON_train610.npz'
trainpin=next(h for k,h in qref['source_SHA256'].items() if k.endswith('MSRA_ON_train610.npz'))
assert sha(trainpath)==trainpin
with np.load(trainpath,allow_pickle=False) as f:trids=f['ids'].tolist()
test=load_npz(base_archive)
off,on=(load_npz(H/f'frozen_upstream/{tag}.npz') for tag in ('MSRA_OFF','MSRA_ON'))
ids=on['ids'];dlabels=on['labels'];tids=test['record_ids'];tlabels=test['labels']
assert np.array_equal(ids,off['ids']) and np.array_equal(dlabels,off['labels'])
devrows=[x.rsplit('\t',1) for x in D.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
assert ids.tolist()==[r[0] for r in devrows] and dlabels.tolist()==[CLASS_NAMES.index(r[1]) for r in devrows]
assert len(set(ids))==len(set(tids))==len(ids)==len(tids)==79 and len(set(trids))==610
def img(l):return {j for s in l for j in s.replace(',',' ').split()}
for a,b in [(ids,tids),(ids,trids),(tids,trids)]:
 assert not set(a)&set(b) and not img(a)&img(b)
# Verify the original 79 historical dev inputs against a separately saved original MSRA-on capture.
refpath=H.parent/'ei_raw_patch_region_probe_20261108/val_baseline_reference.npz'
with np.load(refpath,allow_pickle=False) as z:
 assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],dlabels)
 exact={}
 for k in ('baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits'):
  a=z[k].astype(float);b=on[k].astype(float)
  assert a.shape==b.shape
  exact[k]=dict(max_abs_difference=float(np.abs(a-b).max()),argmax_equal=bool(np.array_equal(a.argmax(1),b.argmax(1))))
  assert np.array_equal(a,b),(k,exact[k])
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.set_grad_enabled(False)
dlogits,_=infer(on,off)
sel=np.array(p['selected_indices'])
T={a:test[a+'_logits'] for a in dlogits}
metrics_ref={r['arm']:r for r in rows(P/'results/complete_metrics.csv')}
for a,z in T.items():
 p0=softmax(z.astype(float),axis=1)
 assert np.allclose(p0,test[a+'_probabilities'],atol=1e-14,rtol=0)
 v=evaluate(z,tlabels)['metrics']['softmax']
 assert all(abs(v[k]-float(metrics_ref[a][k]))<1e-13 for k in ('mAP','mAUC','F1','accuracy','mS2','Precision','Recall'))
groups={'test79':(tids,tlabels,T),'dev79':(ids,dlabels,dlogits),'dev40':(ids[sel],dlabels[sel],{a:z[sel] for a,z in dlogits.items()}),
 'pooled119':(np.r_[tids,ids[sel]],np.r_[tlabels,dlabels[sel]],{a:np.concatenate((z,dlogits[a][sel])) for a,z in T.items()})}
overall=[]; cls=[];pred=[];cm={}
for label,(I,Y,Z) in groups.items():
 B=(Z['M000'].argmax(1)==Y);cm[label]={}
 for a,z in sorted(Z.items()):
  m=evaluate(z,Y)['metrics']['softmax'];prob=softmax(z.astype(float),axis=1)
  v=z.argmax(1); b=v==Y
  s=np.minimum((prob.max(1)*15).astype(int),14)
  ece=np.abs(np.bincount(s,weights=b-prob.max(1),minlength=15)).sum()/len(Y)
  overall.append(dict(split=label,arm=a,N=len(Y),correct=int(b.sum()),**{k:m[k] for k in ('accuracy','Precision','Recall','F1','mAP','mAUC','mS2')},
     macro_specificity=float(np.mean(m['specificity'])),Kappa=float(cohen_kappa_score(Y,v,labels=range(4))),ECE_15=float(ece),
     corrected_vs_EI=int((b&~B).sum()),new_errors_vs_EI=int((B&~b).sum())))
  cm[label][a]=m['confusion_matrix']
  for c,C in enumerate(CLASS_NAMES):
   cls.append(dict(split=label,arm=a,label=C,support=m['class_support'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],
      F1=m['class_F1'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Specificity=m['specificity'][c],S2=m['class_S2'][c]))
  for j,(Id,Yj) in enumerate(zip(I,Y,strict=True)):
   source='test' if label=='test79' or label=='pooled119' and j<79 else 'dev'
   pred.append(dict(split=label,source=source,arm=a,record_id=Id,truth=CLASS_NAMES[Yj],prediction=CLASS_NAMES[v[j]],
                    correct=bool(b[j]),**{f'p_{CLASS_NAMES[c]}':prob[j,c] for c in range(4)}))
assert next(r for r in overall if r['split']=='test79' and r['arm']=='M111')['correct']==66
outcsv('all_metrics.csv',overall);outcsv('per_class_metrics.csv',cls);outcsv('per_record_predictions.csv',pred)
outcsv('dev40_selected.csv',[dict(original_index=i,record_id=ids[i],truth=CLASS_NAMES[dlabels[i]]) for i in sel])
outjson('confusion_matrices.json',cm)
outjson('execution.json',dict(status='COMPLETE_RETROSPECTIVE_POOLED_NOT_INDEPENDENT',old_test_replayed_from_saved_scores=True,
   old_test_new_forward=False,dev79_forward=True,no_training_updates=True,patient_overlap='UNKNOWN',record_and_path_overlap=0,
   source_hashes={**d,str(base_archive):sha(base_archive),str(D):sha(D),str(trainpath):sha(trainpath),str(refpath):sha(refpath)},dev_history_reproduction=exact))
S={ (r['split'],r['arm']):r for r in overall}; arms=['M000','M100','M110','M111']
L=['# MMC-AMD 固定模型混合样本复算','',
 '按固定规则从正式开发集79条中抽40条，各真类10条，与原正式测试79条组成119条补充汇总集。没有用旧内部122条；它们曾参与上游训练。混合集包含历史开发数据，不能替代正式独立测试。','',
 '服务器只重放79条原开发记录，未打开原测试图像。原测试直接使用保存的八组原始分数；模型版本固定，不拟合、不更新或改阈值。来源哈希与历史开发 MSRA 输出逐值匹配，原测试保存分数复算通过。两来源与训练池均无记录ID和图像路径交叉，患者级独立性未知。','',
 '|范围|组别|正确数|Accuracy|Macro-F1|mAP|mAUC|mS2|较EI纠错／新增错误|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for split in ('test79','dev40','pooled119'):
 for arm in arms:
  q=S[split,arm];L.append('|'+ '|'.join([split,arm,f"{q['correct']}/{q['N']}",*(f'{100*q[k]:.2f}%' for k in ('accuracy','F1','mAP','mAUC','mS2')),f"{q['corrected_vs_EI']}／{q['new_errors_vs_EI']}"])+'|')
L+=['','mAP、mAUC在拼接后的逐病例概率上重新计算，没有平均两个数据来源的指标。完整八组、全部宏指标、逐类结果和样本表见同目录。']
with (H/'MMC-AMD混合集复算报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
files=['protocol.json','server_delivery.json','all_metrics.csv','per_class_metrics.csv','per_record_predictions.csv','dev40_selected.csv','confusion_matrices.json','execution.json','MMC-AMD混合集复算报告.md',Path(__file__).name]
with (H/'results_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for name in files:f.write(sha(H/name)+'  '+name+'\n')
print('\n'.join(L[6:]))