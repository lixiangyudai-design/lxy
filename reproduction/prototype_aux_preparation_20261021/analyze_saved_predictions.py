"""Independent saved-prediction audit. Run locally after small file download."""
from pathlib import Path
import json,hashlib,datetime
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,precision_recall_fscore_support,accuracy_score
P=Path(__file__).resolve().parent;D=P/'verified_small'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(name,obj):
    with (P/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False)
def measures(s,y):
    oh=np.eye(4)[y];pred=s.argmax(1);cm=confusion_matrix(y,pred,labels=range(4));tp=np.diag(cm)
    r=tp/cm.sum(1);tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;sp=tn/(cm.sum()-cm.sum(1));s2=2*r*sp/(r+sp)
    pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=range(4),zero_division=0)
    return dict(mAP=float(average_precision_score(oh,s,average='macro')),mAUC=float(roc_auc_score(oh,s,average='macro')),mS2=float(s2.mean()),Precision=float(pr.mean()),Recall=float(rc.mean()),F1=float(f1.mean()),Accuracy=float(accuracy_score(y,pred)),class_AP=average_precision_score(oh,s,average=None).tolist(),recall=r.tolist(),confusion_matrix=cm.tolist())
ref=read(D/'baseline_msra_reference.json')
assert hashlib.sha256((P/'baseline_validation.npz').read_bytes()).hexdigest()==ref['validation_npz_sha256']
receipt=read(D/'independent_CPU_verification.json');assert receipt['state']=='passed' and receipt['CPU_only'] and receipt['no_inference']
for rel,h in receipt['files'].items():
    f=D/rel
    if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==h,rel
baseline=np.load(P/'baseline_validation.npz',allow_pickle=False)
bm=measures(baseline['scores'],baseline['labels']);arms={};arrays={};traces={}
for arm in ['control','prototype']:
    root=D/arm;c=read(root/'completed.json');assert c['state']=='completed' and c['iterations']==1470 and not (root/'failed.json').exists()
    vals=[];arrays[arm]={}
    for step in range(0,1471,147):
        a=np.load(root/f'validation_step{step:04d}.npz',allow_pickle=False)
        assert np.array_equal(a['ids'],baseline['ids']) and np.array_equal(a['labels'],baseline['labels'])
        if step==0:assert np.array_equal(a['scores'],baseline['scores'])
        m=measures(a['scores'],a['labels']);j=read(root/f'validation_step{step:04d}.json')['metrics']
        for k in ['mAP','mAUC','mS2']:assert abs(m[k]-j[k])<1e-10
        assert np.allclose(m['recall'],j['recall'],atol=1e-12) and m['confusion_matrix']==j['confusion_matrix']
        vals.append(dict(iteration=step,metrics=m));arrays[arm][step]=dict(ids=a['ids'],labels=a['labels'],scores=a['scores'])
    best=max(vals,key=lambda x:x['metrics']['mAP']);assert best['iteration']==c['best_by_raw_mAP']['iteration']
    trace=[json.loads(x) for x in (root/'training_components.jsonl').read_text().splitlines()]
    assert len(trace)==1470 and [x['iteration'] for x in trace]==list(range(1,1471))
    lam=c['prototype_lambda']
    assert all(abs(x['lambda']-(lam*min(x['iteration']/147,1) if arm=='prototype' else 0))<1e-12 for x in trace)
    assert all(np.isfinite(x[k]) for x in trace for k in ['original_loss','prototype_loss','total_loss','lr_after_step'])
    for i,x in enumerate(trace,1):
        f=i/147 if i<147 else .001+.999*.5*(1+np.cos(np.pi*min(1,(i-147)/(1470-147))))
        assert abs(x['lr_after_step']-.0001*f)<1e-12
    probes=[dict(iteration=x['iteration'],modalities=x['gradient_probes']) for x in trace if x.get('gradient_probes')]
    traces[arm]=trace
    arms[arm]=dict(best=best,final=vals[-1],all_validation=vals,gradient_probes=probes,accepted_vs_start=best['metrics']['mAP']>bm['mAP']+1e-10 and best['metrics']['mS2']>=bm['mS2']-1e-10,first147_original_loss=float(np.mean([x['original_loss'] for x in trace[:147]])),last147_original_loss=float(np.mean([x['original_loss'] for x in trace[-147:]])),first147_prototype_loss=float(np.mean([x['prototype_loss'] for x in trace[:147]])),last147_prototype_loss=float(np.mean([x['prototype_loss'] for x in trace[-147:]])))
for a,b in zip(traces['control'],traces['prototype']):
    for k in ['iteration','ids','labels','sampled_input_sha256','full_input_sha256']:assert a.get(k)==b.get(k),(a['iteration'],k)
full_steps=[x['iteration'] for x in traces['control'] if 'full_input_sha256'in x];assert full_steps==[1]+list(range(147,1471,147))
paired=[]
for step in range(0,1471,147):
    am=arms['control']['all_validation'][step//147]['metrics'];pm=arms['prototype']['all_validation'][step//147]['metrics']
    paired.append(dict(iteration=step,difference_pp={k:100*(pm[k]-am[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy']}))
case_flips={}
for comparison in ['start','control_same_step','control_best']:
    best=arms['prototype']['best'];step=best['iteration'];p=arrays['prototype'][step]
    a=baseline if comparison=='start' else arrays['control'][step if comparison=='control_same_step' else arms['control']['best']['iteration']]
    yp=p['scores'].argmax(1);ya=a['scores'].argmax(1);y=p['labels']
    case_flips[comparison]=[dict(id=str(p['ids'][i]),label=int(y[i]),previous=int(ya[i]),prototype=int(yp[i]),previous_correct=bool(ya[i]==y[i]),prototype_correct=bool(yp[i]==y[i])) for i in np.flatnonzero(yp!=ya)]
cb=arms['control']['best']['metrics'];pb=arms['prototype']['best']['metrics']
result=dict(state='verified',time=datetime.datetime.now().astimezone().isoformat(),baseline=bm,arms=arms,paired_same_step_differences=paired,best_vs_best_difference_pp={k:100*(pb[k]-cb[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy']},prototype_best_vs_start_pp={k:100*(pb[k]-bm[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy']},case_flips=case_flips,matched1470_id_and_sampled_input_traces=True,matched_full_input_probe_steps=full_steps,additional_prototype_effect_supported=arms['prototype']['accepted_vs_start'] and pb['mAP']>cb['mAP']+1e-10 and pb['mS2']>=cb['mS2']-1e-10,no_Test=True,server_remains_on=True)
write('independent_analysis.json',result)
print(json.dumps({k:v for k,v in result.items() if k not in ['arms','case_flips','paired_same_step_differences']}))
