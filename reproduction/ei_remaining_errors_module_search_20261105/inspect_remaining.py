from pathlib import Path
import json,csv,hashlib,datetime
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;S=R/'ei_median_method_difference_audit_20261105';O=R/'ei_oct_centered_median_offline_20261104'
reads={}
def arr(p):
 reads[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
a=arr(S/'input_pack.npz');z=arr(S/'four_way_outputs.npz');b=arr(O/'median_offline_outputs.npz')
assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['labels'],b['labels']) and np.array_equal(z['CENTERED_SCORE_MEDIAN'],b['median'])
cl=['no_amd','dry_amd','pcv','wet_amd'];y=a['labels'];cfp=a['mean_cfp'];oct=b['median_OCT_scores'];final=z['CENTERED_SCORE_MEDIAN'];fp=final.argmax(1);cp=cfp.argmax(1);op=oct.argmax(1)
rows=[];counts=dict(A_CFP_only_correct_fusion_wrong=0,B_both_branches_wrong_fusion_wrong=0,C_OCT_only_correct_fusion_wrong=0,both_correct_fusion_wrong=0,shared_negative_margin_barrier=0)
for i in range(79):
 if fp[i]==y[i]:continue
 cc=cp[i]==y[i];oc=op[i]==y[i];key='A_CFP_only_correct_fusion_wrong' if cc and not oc else 'C_OCT_only_correct_fusion_wrong' if oc and not cc else 'both_correct_fusion_wrong' if cc and oc else 'B_both_branches_wrong_fusion_wrong';counts[key]+=1
 competitors=[c for c in range(4) if c!=y[i] and cfp[i,y[i]]<cfp[i,c] and oct[i,y[i]]<oct[i,c]]
 if competitors:counts['shared_negative_margin_barrier']+=1
 r=dict(record_id=str(a['ids'][i]),true_class=cl[y[i]],K=int(a['counts'][i]),CFP_prediction=cl[cp[i]],OCT_robust_prediction=cl[op[i]],final_prediction=cl[fp[i]],group=key,CFP_weight=float(a['mean_route'][i,0]),OCT_weight=float(a['mean_route'][i,1]),common_wrong_competitors=json.dumps([cl[c] for c in competitors]),scalar_reweighting_shared_negative_barrier=bool(competitors),CFP_true_minus_final_wrong=float(cfp[i,y[i]]-cfp[i,fp[i]]),OCT_true_minus_final_wrong=float(oct[i,y[i]]-oct[i,fp[i]]),final_true_minus_final_wrong=float(final[i,y[i]]-final[i,fp[i]]))
 rows.append(r)
assert len(rows)==9 and sum(counts[k] for k in ['A_CFP_only_correct_fusion_wrong','B_both_branches_wrong_fusion_wrong','C_OCT_only_correct_fusion_wrong','both_correct_fusion_wrong'])==9
with (H/'当前9例错误与分支证据.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(time=datetime.datetime.now().astimezone().isoformat(),current_correct=int((fp==y).sum()),errors=len(rows),error_counts=counts,error_K={str(k):sum(r['K']==k for r in rows) for k in sorted(set(r['K'] for r in rows))},classes={cl[c]:dict(total=int((y==c).sum()),correct=int(((y==c)&(fp==y)).sum()),errors=int(((y==c)&(fp!=y)).sum())) for c in range(4)},all79_OCT_weights=dict(min=float(a['mean_route'][:,1].min()),max=float(a['mean_route'][:,1].max())),inputs=reads,no_Test=True,new_inference=0,new_training=0,limits='Both branches already conditioned byINT; top1 errors alone do not imply no useful latent information. Shared negative margins only constrain fixed branch scores with nonnegative class-shared scalar weights.')
with (H/'remaining_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False))
