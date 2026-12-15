"""Independent alignment of historical92 saved interventions, without forward."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;OLD=R/'ei_oct_redundancy_complementarity_audit_20261025'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest={}
for line in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
 if '  ' in line:
  digest,n=line.split('  ',1);manifest[n]=digest
for n in ['逐图移除贡献明细.csv','local_actual_read_files_SHA256.json','loo_outputs.npz']:assert sha(OLD/n)==manifest[n]
with np.load(OLD/'loo_outputs.npz',allow_pickle=False) as z:lo={k:z[k].copy() for k in z.files}
with np.load(R/'lmf_integration_zero_train_20261104/verified_download/baseline_reproduction.npz',allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
with (OLD/'逐图移除贡献明细.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
by={(r['record_id'],int(r['removed_sorted_index'])):r for r in rows};assert len(by)==92
assert lo['class_order'].tolist()==['no_amd','dry_amd','pcv','wet_amd']
counts=dict(corrected=0,new_error=0,wrong_class_change=0,unchanged=0)
for i,j,scores in zip(lo['record_indices'],lo['removed_indices'],lo['logits']):
 rid=str(ref['ids'][i]);r=by[(rid,int(j))];assert np.array_equal(scores,np.array([float(r[f'LOO_logit_{c}']) for c in range(4)],dtype=np.float32))
 true=int(ref['labels'][i]);before=int(ref['mean'][i].argmax());after=int(scores.argmax())
 key='unchanged' if before==after else 'corrected' if before!=true and after==true else 'new_error' if before==true and after!=true else 'wrong_class_change'
 counts[key]+=1
assert counts==dict(corrected=2,new_error=3,wrong_class_change=1,unchanged=86)
out=dict(state='VERIFIED',native_arrays_and_CSV_all92_exact=True,historical_CSV_SHA256_verified=True,counts=counts,no_forward=True,no_updates=True,no_Test=True)
with (H/'干预原始数组独立复核.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
with (H/'补充复核说明.md').open('x',encoding='utf-8') as f:f.write('历史92次干预的原始数组与逐行CSV再次独立比对：全部logits逐值相同，记录索引和移除索引完全对齐；2改对、3新增错误、1改变错误类别、86类别不变。CSV历史SHA也已核对。未重新运行任何干预。\n\n无标签可观察量方面，正确多图记录的中心化类别分数方差范围0.1438–8.0224，错误记录0.6872–7.0436；逐图最大概率跨度范围分别0.0015–0.4419和0.2230–0.4141。错误组描述性中位数较大，但范围重叠，不能据此生成可靠阈值，也不能从“分歧较大”推出哪个类别正确。\n')
allfiles=[p for p in H.iterdir() if p.is_file() and p.name not in ['SHA256SUMS.txt','补充SHA256SUMS.txt']]
with (H/'补充SHA256SUMS.txt').open('x',encoding='utf-8') as f:
 for p in sorted(allfiles):f.write(sha(p)+'  '+p.name+'\n')
print(json.dumps(out))
