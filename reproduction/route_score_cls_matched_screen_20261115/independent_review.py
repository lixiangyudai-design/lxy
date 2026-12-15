"""Read-only head replay and independent confusion/ranking arithmetic."""
from pathlib import Path
import json,csv,hashlib,math,datetime
import numpy as np
import torch
from matched_readout import MatchedContextReadout
from stable_route_kernel import apply_route_residual
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def metric(z,y):
    z=z.astype(np.float64);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);pred=z.argmax(1)
    cm=np.zeros((4,4),dtype=int);np.add.at(cm,(y,pred),1);tp=cm.diagonal().astype(float);n=cm.sum(1);cols=cm.sum(0)
    r=tp/n;p=np.divide(tp,cols,out=np.zeros(4),where=cols>0);f=np.divide(2*p*r,p+r,out=np.zeros(4),where=p+r>0);tn=len(y)-n-cols+tp;sp=tn/(len(y)-n);s2=np.divide(2*r*sp,r+sp,out=np.zeros(4),where=r+sp>0)
    aps=[];aucs=[]
    for j in range(4):
        t=y==j;s=q[:,j];order=np.argsort(-s,kind='stable');ss=s[order];tt=t[order].astype(int);ends=np.r_[np.where(ss[1:]!=ss[:-1])[0],len(y)-1];cum=np.cumsum(tt)[ends]
        aps.append(float(np.sum(np.diff(np.r_[0,cum])/t.sum()*cum/(ends+1))))
        pos=s[t];neg=s[~t];aucs.append(float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))))
    return dict(mAP=float(np.mean(aps)),mAUC=float(np.mean(aucs)),mS2=float(s2.mean()),Precision=float(p.mean()),Recall=float(r.mean()),F1=float(f.mean()),accuracy=float((pred==y).mean()),recall=r.tolist(),class_precision=p.tolist(),class_F1=f.tolist(),class_AP=aps,class_AUC=aucs,confusion_matrix=cm.tolist())
def independent_scale(f,o,g,y,base,d):
    roots=[(1.,True)]
    for i in np.where(base.argmax(1)==y)[0]:
        for j in range(4):
            if j==y[i]:continue
            a=float(g[i,0])*(float(f[i,y[i]])-float(f[i,j]));b=float(g[i,1])*(float(o[i,y[i]])-float(o[i,j]));v=float(d[i,0])
            if a==0 or v==0 or a*v>=0:continue
            ratio=-b/a
            if ratio<=0:continue
            root=math.log(ratio)/v
            if root>=0:roots.append((root,j>y[i]))
    upper=min(a for a,b in roots);closed=all(b for a,b in roots if a==upper)
    return (1. if upper==1 and closed else .99*upper)
def main():
    torch.set_num_threads(4);out=P/'review';out.mkdir(exist_ok=False);c=read(P/'protocol.json');done=read(P/'run/completed.json');full=read(P/'run/metrics_full.json');gates=read(P/'run/protection_gates.json')
    for p,h in done['source_SHA256'].items():assert sha(Path(p))==h,p
    for p,h in c['scripts_SHA256'].items():assert sha(P/p)==h,p
    with np.load(c['input'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    logs=[json.loads(s) for s in (P/'run/steps.jsonl').read_text().splitlines()];models={};counts={};checkpoints={}
    for arm in c['arms']:
        cp=P/'run'/arm/'terminal_raw.pt';assert sha(cp)==done['terminals'][arm]['checkpoint_SHA256'];ck=torch.load(cp,map_location='cpu',weights_only=True);m=MatchedContextReadout().eval();m.load_state_dict(ck['state_dict']);assert sum(v.numel() for v in m.parameters())==9
        assert all(torch.isfinite(v).all() for v in m.parameters())
        ll=[r for r in logs if r['arm']==arm];accepted=[r for r in ll if 'accepted_update' in r]
        assert len(accepted)==done['terminals'][arm]['accepted_updates'] and len(ll)==done['terminals'][arm]['attempts']
        assert ll[-1]['stop']=='NO_COMMON_DESCENT' and ll[-1]['common_t']<=c['training_rule']['LP']['common_descent_minimum']
        assert all(r['loss_after']<=r['loss_before'] for r in accepted)
        counts[arm]=dict(updates=len(accepted),attempts=len(ll));models[arm]=(m,ck['calibration_kappa']);checkpoints[str(cp)]=sha(cp)
    assert counts=={'SCORES_ONLY':{'updates':11,'attempts':12},'SCORES_PLUS_CLS':{'updates':3,'attempts':4}}
    metrics_rows=[];preservation={};bitwise=[];maxscale=0.;sample_changes=[]
    protect=read(Path(c['protection_checker']).parent/'protected_reference_contract.json')
    with (Path(c['protection_checker']).parent/'results/protected_correct_records.csv').open(encoding='utf-8-sig') as q:protected=list(csv.DictReader(q))
    for sub,ii in [('fit488',d['fit_indices']),('internal122',d['internal_indices'])]:
        with np.load(P/'run'/f'{sub}_predictions.npz',allow_pickle=False) as z:arr={k:z[k].copy() for k in z.files}
        assert np.array_equal(arr['record_ids'],d['record_ids'][ii]) and np.array_equal(arr['labels'],d['labels'][ii]);y=arr['labels'];ids=arr['record_ids'];base=arr['PROTECTED_ANCHOR_logits'];old=base.argmax(1)
        ff,oo,gg=[torch.from_numpy(d[k][ii].copy()) for k in ['CFP_scores','corrected_OCT_scores','anchor_route']]
        assert np.array_equal(base,d['anchor_logits'][ii]);preservation[sub]={}
        for arm,(m,k) in models.items():
            vv=torch.from_numpy(d[arm][ii].copy())
            with torch.inference_mode():raw=m(vv,ff,oo,gg)
            for suffix,scale in [('RAW',1.),('SAFE',k)]:
                with torch.inference_mode():delta=raw['delta']*np.float32(scale);route=apply_route_residual(gg,delta);logit=(torch.stack((ff,oo),1)*route[:,:,None]).sum(1)
                for key,val in [('logits',logit),('delta',delta),('route',route)]:assert np.array_equal(arr[arm+'_'+suffix+'_'+key],val.numpy())
                bitwise.append(sub+'/'+arm+'_'+suffix)
            if sub=='fit488':
                k2=independent_scale(ff.numpy(),oo.numpy(),gg.numpy(),y,base,arr[arm+'_RAW_delta']);maxscale=max(maxscale,abs(k2-k));assert abs(k2-k)<1e-12
            name=arm+'_SAFE';pred=arr[name+'_logits'].argmax(1);floor=protect['per_subset'][sub];mt=metric(arr[name+'_logits'],y);lookup={str(r):j for j,r in enumerate(ids)}
            lost=[r['record_id'] for r in protected if r['subset']==sub and pred[lookup[r['record_id']]]!=int(r['true_label'])]
            ok=not lost and all(mt[key]>=v for key,v in floor['overall_floors'].items()) and all(a>=b for a,b in zip(mt['recall'],floor['class_recall_floors']))
            assert ok==gates[sub][name]['preservation_passed'];preservation[sub][name]=dict(passed=ok,lost_union_protected_records=len(lost),lost_anchor_correct=int(((old==y)&(pred!=y)).sum()))
        for name in ['PROTECTED_ANCHOR']+[arm+'_'+s for arm in c['arms'] for s in ['RAW','SAFE']]:
            mt=metric(arr[name+'_logits'],y)
            for key,val in mt.items():assert np.allclose(val,full[sub][name][key],rtol=0,atol=1e-14),(sub,name,key)
            pred=arr[name+'_logits'].argmax(1);metrics_rows.append(dict(subset=sub,model=name,**{k:mt[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((pred==y).sum()),corrections=int(((old!=y)&(pred==y)).sum()),new_errors=int(((old==y)&(pred!=y)).sum())))
            for j in np.where(pred!=old)[0]:sample_changes.append(dict(subset=sub,model=name,record_id=str(ids[j]),label=int(y[j]),anchor_prediction=int(old[j]),prediction=int(pred[j]),corrected=bool(pred[j]==y[j]),new_error=bool(old[j]==y[j])))
        if sub=='fit488':
            # The three union-protected records are already wrong in the anchor, not newly damaged.
            for arm in c['arms']:
                safe=arr[arm+'_SAFE_logits'].argmax(1);assert np.array_equal(safe,old)
        else:
            for arm in c['arms']:assert np.array_equal(arr[arm+'_SAFE_logits'].argmax(1),old)
    for filename,rows in [('independent_metrics.csv',metrics_rows),('changed_cases.csv',sample_changes)]:
        with (out/filename).open('x',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert all(sha(Path(p))==h for p,h in done['source_SHA256'].items())
    save(out/'independent_review_receipt.json',dict(state='PASS_MATCHED_ENDPOINT_AND_GATE_REVIEW',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256=done['source_SHA256'],checkpoint_SHA256=checkpoints,counts=counts,all8_endpoints_bitwise=bitwise,independent_AP='Tied precision-recall increments',independent_AUC='Positive-negative pair comparison with half ties',metric_tolerance=1e-14,independent_safe_scale_max_error=maxscale,preservation=preservation,safe_class_predictions_equal_anchor_both_subsets=True,union_fit3_not_new_regressions=True,additional_training_updates=0,no_Test=True,no_DEV79=True,no_next_experiment=True))
    print(json.dumps(dict(state='PASS_MATCHED_ENDPOINT_AND_GATE_REVIEW',counts=counts,safe_scale_max_error=maxscale),ensure_ascii=False))
if __name__=='__main__':main()
