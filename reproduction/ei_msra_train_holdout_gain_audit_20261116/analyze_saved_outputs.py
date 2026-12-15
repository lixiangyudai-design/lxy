"""CPU-only arithmetic on the paired frozen outputs; no model execution."""
from pathlib import Path
import sys,json,csv,hashlib,time
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate, CLASS_NAMES

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(name,rows):
    if not rows:return
    with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def save(name,z):
    with (P/name).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def prob(z):
    z=z.astype(np.float64);p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def margin(z,y):
    a=z.astype(np.float64).copy();a[np.arange(len(y)),y]=-np.inf
    return z[np.arange(len(y)),y]-a.max(1)
def summary(x):return dict(min=float(np.min(x)),median=float(np.median(x)),mean=float(np.mean(x)),max=float(np.max(x)))

def main():
    started=time.time();completion=json.loads((P/'completed.json').read_text());assert completion['source_model_unchanged']
    gate=json.loads((P/'权威122基线复现.json').read_text());assert gate['state']=='PASS_BITWISE'
    overall=[];classes=[];records=[];features=[];details={};inputs=[]
    for split in ['fit488','heldout122']:
        file=P/f'{split}_paired_outputs.npz';assert sha(file)==completion['outputs'][split]['SHA256']
        inputs.append(dict(path=str(file),SHA256=sha(file),purpose='paired raw outputs'))
        with np.load(file,allow_pickle=False) as a:z={k:a[k] for k in a.files}
        y=z['labels'];idx=np.arange(len(y));assert len(set(z['ids']))==len(y)
        details[split]={}
        for branch in ['fused','CFP','OCT']:
            off=z['EI_'+branch].astype(np.float64);on=z['MSRA_'+branch].astype(np.float64)
            po=prob(off);pn=prob(on);eo=off.argmax(1)==y;en=on.argmax(1)==y
            gain=~eo&en;harm=eo&~en
            change=off.argmax(1)!=on.argmax(1)
            details[split][branch]=dict(correct_before=int(eo.sum()),correct_after=int(en.sum()),corrected=int(gain.sum()),new_errors=int(harm.sum()),prediction_changed=int(change.sum()),logit_change=summary(np.max(abs(on-off),1)),prob_change=summary(np.max(abs(pn-po),1)),CE_before=float(-np.log(po[idx,y]).mean()),CE_after=float(-np.log(pn[idx,y]).mean()))
            for condition,score in [('EI',off),('MSRA',on)]:
                m=evaluate(score,y)['metrics']['softmax'];p=prob(score)
                row=dict(split=split,branch=branch,condition=condition,N=len(y),correct=int((score.argmax(1)==y).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},cross_entropy=float(-np.log(p[idx,y]).mean()),corrected_vs_EI=int(gain.sum()) if condition=='MSRA' else 0,new_errors_vs_EI=int(harm.sum()) if condition=='MSRA' else 0,prediction_changed=int(change.sum()) if condition=='MSRA' else 0,confusion_matrix=json.dumps(m['confusion_matrix']))
                overall.append(row)
                for c,name in enumerate(CLASS_NAMES):
                    mask=y==c
                    classes.append(dict(split=split,branch=branch,condition=condition,class_name=name,N=int(mask.sum()),correct=int((score[mask].argmax(1)==c).sum()),Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],cross_entropy=float(-np.log(p[mask,c]).mean()),corrected_vs_EI=int(gain[mask].sum()) if condition=='MSRA' else 0,new_errors_vs_EI=int(harm[mask].sum()) if condition=='MSRA' else 0))
            for i,rid in enumerate(z['ids']):
                row=dict(split=split,record_id=rid,true_class=CLASS_NAMES[y[i]],branch=branch,EI_pred=CLASS_NAMES[off[i].argmax()],MSRA_pred=CLASS_NAMES[on[i].argmax()],EI_correct=bool(eo[i]),MSRA_correct=bool(en[i]),corrected=bool(gain[i]),new_error=bool(harm[i]),prediction_changed=bool(change[i]),EI_margin=float(margin(off,y)[i]),MSRA_margin=float(margin(on,y)[i]),EI_true_probability=float(po[i,y[i]]),MSRA_true_probability=float(pn[i,y[i]]))
                for c,name in enumerate(CLASS_NAMES):
                    row.update({f'EI_logit_{name}':float(off[i,c]),f'MSRA_logit_{name}':float(on[i,c]),f'EI_prob_{name}':float(po[i,c]),f'MSRA_prob_{name}':float(pn[i,c])})
                records.append(row)
        for mod in ['CFP','OCT']:
            a=z['EI_'+mod+'_CLS'].astype(np.float64);b=z['MSRA_'+mod+'_CLS'].astype(np.float64)
            cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1));rel=np.linalg.norm(b-a,axis=1)/np.linalg.norm(a,axis=1)
            details[split][mod]['CLS_relative_L2']=summary(rel);details[split][mod]['CLS_cosine']=summary(cos)
            for i,rid in enumerate(z['ids']):features.append(dict(split=split,record_id=rid,true_class=CLASS_NAMES[y[i]],modality=mod,CLS_relative_L2=float(rel[i]),CLS_cosine=float(cos[i]),EI_route_weight=float(z['EI_route'][i,0 if mod=='CFP' else 1]),MSRA_route_weight=float(z['MSRA_route'][i,0 if mod=='CFP' else 1])))
        wo=z['EI_route'].astype(np.float64);wn=z['MSRA_route'].astype(np.float64)
        details[split]['route']=dict(EI_OCT=summary(wo[:,1]),MSRA_OCT=summary(wn[:,1]),max_abs_change=float(abs(wn-wo).max()),EI_fused_matches_OCT=int((z['EI_fused'].argmax(1)==z['EI_OCT'].argmax(1)).sum()),MSRA_fused_matches_OCT=int((z['MSRA_fused'].argmax(1)==z['MSRA_OCT'].argmax(1)).sum()))
        # Exact algebra in float64; native fused sum is originally finite-precision.
        f0=z['EI_CFP'].astype(np.float64);f1=z['MSRA_CFP'].astype(np.float64);o0=z['EI_OCT'].astype(np.float64);o1=z['MSRA_OCT'].astype(np.float64)
        parts=[wo[:,0,None]*(f1-f0),wo[:,1,None]*(o1-o0),(wn-wo)[:,0,None]*f1+(wn-wo)[:,1,None]*o1]
        actual=z['MSRA_fused'].astype(np.float64)-z['EI_fused'].astype(np.float64)
        details[split]['fusion_change_algebra']=dict(CFP_fixed_route_mean_abs=float(abs(parts[0]).mean()),OCT_fixed_route_mean_abs=float(abs(parts[1]).mean()),route_change_mean_abs=float(abs(parts[2]).mean()),native_roundoff_max=float(abs(actual-sum(parts)).max()))
    write('总体与分支完整指标.csv',overall);write('逐类指标与纠错统计.csv',classes);write('逐记录预测变化.csv',records);write('逐记录CLS与路由变化.csv',features)
    with (P/'逐记录有效残差统计.csv').open(encoding='utf-8-sig') as f:res=list(csv.DictReader(f))
    residual_summary=[]
    for split in ['fit488','heldout122']:
        for mod in ['CFP','OCT']:
            selected=[r for r in res if r['split']==split and r['modality']==mod]
            for key in ['patch_input_rms','effective_residual_rms','relative_residual_l2','residual_max_abs','nonzero_residual_fraction']:
                residual_summary.append(dict(split=split,modality=mod,statistic=key,N=len(selected),**summary(np.array([float(r[key]) for r in selected]))))
    write('有效残差分组统计.csv',residual_summary)
    log=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/verified_download/stages/MSRA/training_loss.csv'
    with log.open(encoding='utf-8-sig') as f:training=list(csv.DictReader(f))
    inputs.append(dict(path=str(log),SHA256=sha(log),purpose='existing training log only'))
    details['historical_gradient_evidence']=dict(steps=len(training),norm=summary(np.array([float(r['gradient_norm']) for r in training])),missing_gradient_tensors=sum(int(r['missing_gradient_tensors']) for r in training),sum_LR=float(sum(float(r['lr_before']) for r in training)),zero_LR_steps=sum(float(r['lr_before'])==0 for r in training))
    write('分析输入SHA256.csv',inputs)
    save('数值分析汇总.json',details)
    save('分析执行回执.json',dict(state='COMPLETE_CPU_ARRAY_ANALYSIS',seconds=time.time()-started,model_forward_calls=0,training=False,backward=False,Test=False,dev79=False,metric_source=str(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'),metric_source_SHA256=sha(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py')))
    print(json.dumps(details,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
