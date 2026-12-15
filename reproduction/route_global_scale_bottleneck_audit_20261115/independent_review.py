"""Independent margin-root arithmetic and rank-AUC verification; no model execution."""
from pathlib import Path
import csv,json,hashlib,math,datetime
import numpy as np
P=Path(__file__).resolve().parent;O=P/'review'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def direct(f,o,g,y,d):
    lo,hi,lc,uc,valid=0.,1.,True,True,True
    for j in range(4):
        if j==y:continue
        a=float(g[0])*(float(f[y])-float(f[j]));b=float(g[1])*(float(o[y])-float(o[j]));closed=j>y
        if d==0 or a==0:
            v=a+b if d==0 else b
            if v<0 or v==0 and not closed:valid=False
            continue
        ratio=-b/a
        if ratio<=0:
            if a<0:valid=False
            continue
        root=math.log(ratio)/float(d)
        if a*d>0:
            if root>lo:lo,lc=root,closed
            elif root==lo:lc=lc and closed
        else:
            if root<hi:hi,uc=root,closed
            elif root==hi:uc=uc and closed
    return lo,hi,lc,uc,valid and (lo<hi or lo==hi and lc and uc)
def main():
    O.mkdir(exist_ok=False);c=read(P/'protocol.json');r=read(P/'results/execution_receipt.json');s=read(Path(c['split']));summary=read(P/'results/summary.json')
    for p,h in r['source_SHA256'].items():assert sha(Path(p))==h,p
    with np.load(c['cache'],allow_pickle=False) as z:cache={k:z[k][0].copy() for k in ['CFP','corrected','route']};ids=z['ids'].copy();y=z['labels'].copy()
    ir=rows(P/'results/per_record_k_intervals.csv');maxerr=0.;count=0
    for sub,key in [('fit488','fit_indices'),('internal122','holdout_indices')]:
        ii=np.asarray(s[key]);lookup={str(ids[i]):i for i in ii}
        for row in (a for a in ir if a['subset']==sub):
            i=lookup[row['record_id']];v=direct(cache['CFP'][i],cache['corrected'][i],cache['route'][i],int(y[i]),float(row['raw_delta']))
            valid=row['valid_interval']=='True';assert v[4]==valid
            if valid:
                for j,k in enumerate(['k_lower','k_upper']):maxerr=max(maxerr,abs(v[j]-float(row[k])))
                assert v[2]==(row['lower_closed']=='True') and v[3]==(row['upper_closed']=='True')
            count+=1
    assert count==1220 and maxerr<1e-12
    vf=rows(P/'results/inference_visible_features.csv');au=rows(P/'results/all_prespecified_feature_AUCs.csv');maxauc=0.
    for row in au:
        q=[a for a in vf if a['subset']==row['subset'] and a['arm']==row['arm'] and a['group'] in ['LOST_CORRECTION','RAW_NEW_ERROR']]
        scores=np.asarray([float(a[row['feature']]) for a in q]);positive=np.asarray([a['group']=='LOST_CORRECTION' for a in q]);order=np.argsort(scores,kind='stable');ranks=np.empty(len(q));j=0
        while j<len(q):
            k=j+1
            while k<len(q) and scores[order[k]]==scores[order[j]]:k+=1
            ranks[order[j:k]]=(j+1+k)/2;j=k
        n=positive.sum();m=len(q)-n;auc=float((ranks[positive].sum()-n*(n+1)/2)/(n*m));maxauc=max(maxauc,abs(auc-float(row['unflipped_descriptive_AUC'])))
    assert maxauc<1e-14
    common=[a for a in ir if a['arm']=='COMMON'];binding=[a for a in rows(P/'results/fit_protection_constraints.csv') if a['arm']=='COMMON' and a['binding']=='True'];assert len(binding)==1
    upper=float(binding[0]['safe_k_upper'])
    for sub,expected in [('fit488',18),('internal122',5)]:
        lost=[a for a in common if a['subset']==sub and a['group']=='LOST_CORRECTION'];assert len(lost)==expected
        assert all(float(a['k_lower'])>upper for a in lost)
        assert all(a['intersects_full_fit449_safe_interval']=='False' for a in lost)
    out=dict(state='PASS_INDEPENDENT_INTERVAL_AND_DESCRIPTOR_REVIEW',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),intervals_recomputed=count,max_k_boundary_error=maxerr,alternative_formula='gf*(fy-fj)*exp(k*delta)+go*(oy-oj) class-margin roots',AUC_rank_sum_max_error=maxauc,common_lost_training_all_blocked=18,common_lost_internal_all_blocked=5,no_learned_rule=True,no_training=True,no_model_forward=True,no_Test=True,no_DEV79=True,conclusion='Global scalar bottleneck demonstrated for fixed directions; learnable case selection still INCONCLUSIVE',source_SHA256={str(p):sha(p) for p in [P/'protocol.json',P/'audit_scale.py',P/'results/per_record_k_intervals.csv',P/'results/fit_protection_constraints.csv',P/'results/inference_visible_features.csv',P/'results/all_prespecified_feature_AUCs.csv']})
    with (O/'independent_review_receipt.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:out[k] for k in ['state','intervals_recomputed','max_k_boundary_error','AUC_rank_sum_max_error']},ensure_ascii=False))
if __name__=='__main__':main()
