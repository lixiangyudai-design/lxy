"""No fitting. Verify endpoints, safe scales, metrics and actual set changes."""
from pathlib import Path
from fractions import Fraction
import json,csv,hashlib,math,datetime
import numpy as np
import torch
from affine_readout import AffineRouteCorrection,replay
P=Path(__file__).resolve().parent;O=P/'review';READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ap_auc(y,s):
    order=np.argsort(-s,kind='stable');t=y[order].astype(int);v=s[order]
    ends=np.r_[np.where(v[1:]!=v[:-1])[0],len(v)-1];tp=np.cumsum(t)[ends]
    ap=np.sum(np.diff(np.r_[0,tp])/t.sum()*(tp/(ends+1)))
    pos=s[y];neg=s[~y];auc=((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))
    return float(ap),float(auc)
def metric(z,y):
    z=z.astype(np.float64);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);pred=z.argmax(1)
    cm=np.zeros((4,4),dtype=int);np.add.at(cm,(y,pred),1);tp=cm.diagonal().astype(float);n=cm.sum(1);cols=cm.sum(0)
    r=tp/n;p=np.divide(tp,cols,out=np.zeros(4),where=cols>0);f=np.divide(2*p*r,p+r,out=np.zeros(4),where=p+r>0)
    tn=len(y)-n-cols+tp;sp=tn/(len(y)-n);s2=np.divide(2*r*sp,r+sp,out=np.zeros(4),where=r+sp>0)
    ap,auc=map(list,zip(*(ap_auc(y==c,q[:,c]) for c in range(4))))
    return dict(mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),mS2=float(s2.mean()),Precision=float(p.mean()),Recall=float(r.mean()),F1=float(f.mean()),accuracy=float((pred==y).mean()),recall=r.tolist(),class_precision=p.tolist(),class_F1=f.tolist(),class_AP=ap,class_AUC=auc,confusion_matrix=cm.tolist())
def independent_scale(f,o,g,y,baseline,delta):
    # Independently enumerate each true-versus-competitor margin root in route weight.
    roots=[]
    for i in np.where(baseline.argmax(1)==y)[0]:
        d=float(delta[i,0]);target=int(y[i])
        if d==0:continue
        orig=float(g[i,0])/(float(g[i,0])+float(g[i,1]));q=math.log(float(g[i,0]))-math.log(float(g[i,1]))
        for j in range(4):
            if j==target:continue
            fm=Fraction(float(f[i,target]))-Fraction(float(f[i,j]));om=Fraction(float(o[i,target]))-Fraction(float(o[i,j]));slope=fm-om
            if slope==0:continue
            w=-om/slope
            if not 0<w<1:continue
            # Only roots approached from a currently correct margin can be first losses.
            if (d>0 and slope<0 and float(w)>=orig) or (d<0 and slope>0 and float(w)<=orig):
                odds=w/(1-w);qroot=math.log(odds.numerator)-math.log(odds.denominator);k=(qroot-q)/d
                if k>=0:roots.append((k,j>target))
    roots.append((1.,True));upper=min(a for a,b in roots);closed=all(b for a,b in roots if a==upper)
    return 1. if upper==1 and closed else .99*upper
def main():
    torch.set_num_threads(4);O.mkdir(exist_ok=False);c=read(P/'protocol.json');done=read(P/'run/completed.json');full=read(P/'run/metrics_full.json');gates=read(P/'run/gates.json');split=read(Path(c['sources']['split']))
    for p,h in done['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    for p,h in c['scripts_SHA256'].items():assert sha(mark(P/p))==h,p
    cp=P/'run/ordinary_affine_terminal_raw.pt';assert sha(mark(cp))==done['checkpoint_SHA256'];ck=torch.load(cp,map_location='cpu',weights_only=True)
    m=AffineRouteCorrection().eval();initial={k:v.clone() for k,v in m.state_dict().items()};m.load_state_dict(ck['state_dict'])
    assert all(torch.equal(initial[n],v) for n,v in m.state_dict().items() if n.startswith('hidden.'))
    assert any(not torch.equal(initial[n],v) for n,v in m.state_dict().items() if n.startswith('output.'))
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==9 and all(torch.isfinite(v).all() for v in m.state_dict().values())
    common=AffineRouteCorrection().eval();cc=torch.load(mark(Path(c['historical_affine_checkpoint'])),map_location='cpu',weights_only=True);common.load_state_dict(cc['state_dict']);scales={'ORDINARY':ck['calibration_kappa'],'COMMON':cc['calibration_kappa']}
    trace=P/'run/steps.jsonl';mark(trace);logs=[json.loads(x) for x in trace.read_text().splitlines()];accepted=[x for x in logs if 'accepted_update' in x]
    assert len(accepted)==156 and len(logs)==157 and logs[-1]['stop']=='BACKTRACK_LIMIT'
    assert all(x['loss_after']<=x['loss_before'] for x in accepted)
    src=Path(c['sources']['cache']);mark(src)
    with np.load(src,allow_pickle=False) as z:cache={k:z[k].copy() for k in ['ids','labels','steps','CFP','corrected','route','prediction']}
    assert cache['steps'][0]==0;recomputed=[];allstats={};casebook=[];paired=[];bitwise=[];recm={}
    for sub,ikey,idkey in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
        idx=np.asarray(split[ikey]);ids=cache['ids'][idx];y=cache['labels'][idx];assert ids.tolist()==split[idkey]
        f,o,g=[torch.from_numpy(cache[k][0,idx].copy()) for k in ['CFP','corrected','route']]
        path=P/'run'/f'{sub}_predictions.npz';mark(path)
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        assert np.array_equal(ids,arrays['record_ids']) and np.array_equal(y,arrays['labels'])
        assert np.array_equal(arrays['BASELINE_logits'],cache['prediction'][0,idx]);base=arrays['BASELINE_logits'].argmax(1);oldgood=base==y
        for prefix,model in [('ORDINARY',m),('COMMON',common)]:
            for suffix,k in [('RAW',1.),('SAFE',scales[prefix])]:
                values=replay(model,f,o,g,k)
                for a,v in values.items():assert np.array_equal(v,arrays[prefix+'_'+suffix+'_'+a]),(sub,prefix,suffix,a)
                bitwise.append(sub+'/'+prefix+'_'+suffix)
            if sub=='fit488':
                raw=arrays[prefix+'_RAW_delta'];ind=independent_scale(f.numpy(),o.numpy(),g.numpy(),y,arrays['BASELINE_logits'],raw)
                assert abs(ind-scales[prefix])<1e-12,(prefix,ind,scales[prefix])
                assert not (oldgood&(arrays[prefix+'_SAFE_logits'].argmax(1)!=y)).any()
        allstats[sub]={};recm[sub]={}
        for n in c['arms']:
            z=arrays[n+'_logits'];mt=metric(z,y);recm[sub][n]=mt
            for key,v in mt.items():assert np.allclose(v,full[sub][n][key],rtol=0,atol=1e-14),(sub,n,key)
            pred=z.argmax(1);st=dict(correct_count=int((pred==y).sum()),corrections=int(((~oldgood)&(pred==y)).sum()),new_errors=int((oldgood&(pred!=y)).sum()));allstats[sub][n]=st
            recomputed.append(dict(subset=sub,model=n,**{k:mt[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st))
            for j in np.where(pred!=base)[0]:casebook.append(dict(subset=sub,model=n,record_id=str(ids[j]),label=int(y[j]),baseline_prediction=int(base[j]),prediction=int(pred[j]),corrected=bool(pred[j]==y[j]),new_error=bool(oldgood[j])))
        for prefix in ['ORDINARY','COMMON']:
            raw=arrays[prefix+'_RAW_logits'].argmax(1);safe=arrays[prefix+'_SAFE_logits'].argmax(1)
            rawcorrect=(~oldgood)&(raw==y);safecorrect=(~oldgood)&(safe==y);rawnew=oldgood&(raw!=y);safenew=oldgood&(safe!=y)
            paired.append(dict(subset=sub,direction=prefix,raw_corrections=int(rawcorrect.sum()),safe_corrections=int(safecorrect.sum()),same_corrections_retained=int((rawcorrect&safecorrect).sum()),raw_corrections_lost=int((rawcorrect&~safecorrect).sum()),safe_only_corrections=int((~rawcorrect&safecorrect).sum()),raw_new_errors=int(rawnew.sum()),safe_new_errors=int(safenew.sum()),raw_new_errors_prevented=int((rawnew&~safenew).sum()),safe_only_new_errors=int((~rawnew&safenew).sum())))
    for n in ['COMMON_SAFE','ORDINARY_SAFE']:
        a=recm['internal122'][n];b=recm['internal122']['BASELINE'];co=recm['internal122']['GLOBAL_CONSTANT_REFERENCE'];st=allstats['internal122'][n];fs=allstats['fit488'][n];cs=allstats['internal122']['GLOBAL_CONSTANT_REFERENCE']
        gate=dict(base_candidate=fs['corrections']>=2 and fs['new_errors']==0 and st['corrections']>=1 and st['new_errors']==0 and all(a[k]>=b[k] for k in ['mAP','mAUC','mS2','F1']) and all(x>=z for x,z in zip(a['recall'],b['recall'])),above_constant=st['correct_count']>=cs['correct_count'] and st['new_errors']<=cs['new_errors'] and a['F1']>co['F1'] and a['mAP']>=co['mAP'])
        assert gate==gates[n]
    assert all(sha(Path(p))==h for p,h in READS.items())
    tab(O/'independently_recomputed_metrics.csv',recomputed);tab(O/'actual_calibration_tradeoffs.csv',paired);tab(O/'changed_cases.csv',casebook)
    save(O/'independent_review_receipt.json',dict(state='PASS_FIXED_MECHANISM_REVIEW',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256=READS,bitwise_endpoints_verified=bitwise,AP_calculation='Own tied-group precision-recall increments',AUC_calculation='Own positive-negative pair comparisons with half-credit ties',metric_max_tolerance=1e-14,analytic_safe_scales_independently_recomputed=True,hidden_unchanged=True,total_parameters=97,trainable_parameters=9,accepted_updates=156,attempts=157,new_training_in_review=False,prior_nonlinear_NO_GO_unchanged=True,independent_generalization=False,Test=False,DEV79=False,no_next_experiment=True))
    print(json.dumps(dict(state='PASS_FIXED_MECHANISM_REVIEW',calibration_tradeoffs=[p for p in paired if p['subset']=='internal122']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
