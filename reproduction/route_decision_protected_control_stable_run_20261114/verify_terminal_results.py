"""Recompute existing endpoints and metrics only; no training or model selection."""
from pathlib import Path
import json,csv,hashlib,time
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support
from route_residual import RouteConditionedResidual
P=Path(__file__).resolve().parent;O=P/'run';T=time.monotonic();READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def table(name,rows):
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(logits,y):
    z=logits.astype(np.float64);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True);pred=q.argmax(1)
    cm=np.zeros((4,4),int);np.add.at(cm,(y,pred),1)
    tp=cm.diagonal().astype(float);support=cm.sum(1);rec=tp/support
    tn=cm.sum()-cm.sum(0)-support+tp;spec=tn/(len(y)-support)
    s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=rec+spec>0)
    precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],average=None,zero_division=0)
    ap=np.asarray([average_precision_score(y==k,q[:,k]) for k in range(4)]);auc=np.asarray([roc_auc_score(y==k,q[:,k]) for k in range(4)])
    overall=dict(mAP=float(ap.mean()),mAUC=float(auc.mean()),mS2=float(s2.mean()),Precision=float(precision.mean()),Recall=float(recall.mean()),F1=float(f1.mean()),accuracy=float((pred==y).mean()))
    return overall,cm,dict(Precision=precision,Recall=recall,F1=f1,AP=ap,AUC=auc,specificity=spec,mS2=s2,support=support),pred
torch.set_num_threads(4)
c=js(P/'training_protocol.json');done=js(O/'completed.json');gate=js(O/'candidate_gate.json');historical=js(O/'metrics_full.json')
launch=js(P/'authorized_training_launch.json');exit_record=js(P/'authorized_training_exit.json')
assert exit_record['exit_code']==0 and not (O/'failed.json').exists()
assert sha(P/'controlled_fit.py')==launch['runner_SHA256'] and sha(P/'training_protocol.json')==done['config_SHA256']==launch['protocol_SHA256']
for name,h in c['source_SHA256'].items():assert sha(Path(name))==h;mark(Path(name))
split=js(Path(c['data']['split']));all_metrics={};all_stats={};classrows=[];deltas=[];casebook=[];checkpoint_checks=[];maxdiff=0.;forward_calls=0
neutral=RouteConditionedResidual().float().eval();initial={k:v.clone() for k,v in neutral.state_dict().items()}
with np.load(mark(Path(c['data']['cache'])),allow_pickle=False) as z:
    source={k:z[k].copy() for k in ['ids','labels','CFP','corrected','route','prediction']}
assert not set(split['fit_ids'])&set(split['holdout_ids'])
models={}
for arm in c['arms']:
    name=arm['name'];path=O/name/'terminal.pt';assert sha(path)==done['terminals'][name]['checkpoint_SHA256']
    ck=torch.load(mark(path),map_location='cpu',weights_only=True)
    assert ck['accepted_updates']==done['terminals'][name]['accepted_updates']<=200
    assert ck['attempts']==done['terminals'][name]['attempts']<=200 and ck['stop']==done['terminals'][name]['stop']
    st=ck['state_dict'];assert sum(v.numel() for v in st.values())==97
    assert all(torch.equal(st[k],v) for k,v in initial.items() if k.startswith('hidden.'))
    changed=[k for k,v in initial.items() if not torch.equal(st[k],v)]
    assert changed and all(k.startswith('output.') for k in changed)
    assert all(torch.isfinite(v).all() for v in st.values())
    m=RouteConditionedResidual().float().eval();m.load_state_dict(st);models[name]=m
    checkpoint_checks.append(dict(arm=name,checkpoint_SHA256=sha(path),accepted_updates=ck['accepted_updates'],attempts=ck['attempts'],stop=ck['stop'],changed_tensors=changed,hidden88_unchanged=True))
for subset,key,idkey in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
    idx=np.asarray(split[key]);ids=source['ids'][idx];y=source['labels'][idx]
    assert ids.tolist()==split[idkey]
    f=torch.from_numpy(source['CFP'][0,idx]);o=torch.from_numpy(source['corrected'][0,idx]);g=torch.from_numpy(source['route'][0,idx]);base=source['prediction'][0,idx]
    with torch.inference_mode():assert torch.equal(neutral(f,o,g)['prediction'],torch.from_numpy(base))
    forward_calls+=1
    all_metrics[subset]={};all_stats[subset]={}
    arrays={'BASELINE':base}
    for name,m in models.items():
        path=O/name/(subset+'_predictions.npz')
        with np.load(mark(path),allow_pickle=False) as z:
            assert np.array_equal(z['record_ids'],ids) and np.array_equal(z['labels'],y) and np.array_equal(z['baseline_logits'],base)
            saved=z['terminal_logits'].copy()
        with torch.inference_mode():recomputed=m(f,o,g)['prediction'].numpy()
        forward_calls+=1
        assert np.array_equal(saved,recomputed),(subset,name,'checkpoint did not reproduce predictions exactly')
        arrays[name]=saved
    old=base.argmax(1);was_correct=old==y
    for name,logits in arrays.items():
        met,cm,per,pred=metrics(logits,y);ref=historical[subset][name]
        for k,v in met.items():
            error=abs(v-ref[k]);maxdiff=max(maxdiff,error);assert error<1e-12,(subset,name,k,error)
        assert cm.tolist()==ref['confusion_matrix']
        for key,rkey in [('Recall','recall'),('Precision','class_precision'),('F1','class_F1'),('AP','class_AP'),('AUC','class_AUC')]:assert np.max(np.abs(per[key]-ref[rkey]))<1e-12
        stat=dict(correct=int((pred==y).sum()),corrections=int(((~was_correct)&(pred==y)).sum()),new_errors=int((was_correct&(pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()))
        all_metrics[subset][name]=met;all_stats[subset][name]=stat
        deltas.append(dict(subset=subset,model=name,**met,**stat,units='Metrics0to1'))
        for k,cn in enumerate(c['data']['class_order']):classrows.append(dict(subset=subset,model=name,true_class=cn,support=int(per['support'][k]),correct=int(cm[k,k]),**{a:float(per[a][k]) for a in ['Precision','Recall','F1','AP','AUC','specificity','mS2']}))
        if subset=='internal122' and name!='BASELINE':
            for i in np.where(pred!=old)[0]:casebook.append(dict(model=name,record_id=str(ids[i]),true_class=int(y[i]),baseline_prediction=int(old[i]),terminal_prediction=int(pred[i]),corrected=bool(not was_correct[i] and pred[i]==y[i]),new_error=bool(was_correct[i] and pred[i]!=y[i]),CFP_prediction=int(f[i].argmax()),corrected_OCT_prediction=int(o[i].argmax())))
steps=[]
with mark(O/'training_steps.jsonl').open(encoding='utf-8') as q:steps=[json.loads(line) for line in q]
for name in models:
    armsteps=[s for s in steps if s['arm']==name];accepted=[s for s in armsteps if 'accepted_update' in s]
    assert len(accepted)==done['terminals'][name]['accepted_updates']
    assert [s['accepted_update'] for s in accepted]==list(range(1,len(accepted)+1))
    assert armsteps[-1]['stop']==done['terminals'][name]['stop']
    assert accepted[-1]['fit_corrections']==all_stats['fit488'][name]['corrections'] and accepted[-1]['fit_new_errors']==all_stats['fit488'][name]['new_errors']
    if name.startswith('C_'):assert all(s['fit_new_errors']==0 for s in accepted)
cs=all_stats['internal122']['C_COMMON_DIRECTION_PROTECTED'];bs=all_stats['internal122']['B_COMMON_DIRECTION'];fitc=all_stats['fit488']['C_COMMON_DIRECTION_PROTECTED'];cm=all_metrics['internal122']['C_COMMON_DIRECTION_PROTECTED'];bm=all_metrics['internal122']['B_COMMON_DIRECTION'];baseM=all_metrics['internal122']['BASELINE']
fit_ok=fitc['corrections']>=2 and fitc['new_errors']==0
candidate=cs['corrections']>=1 and cs['new_errors']==0 and all(cm[k]>=baseM[k] for k in ['mAP','mAUC','mS2','F1'])
specific=cs['new_errors']<bs['new_errors'] and cs['corrections']-cs['new_errors']>=bs['corrections']-bs['new_errors'] and cm['mAP']>=bm['mAP'] and cm['F1']>=bm['F1']
assert (fit_ok,candidate,specific)==(gate['fit_path_success'],gate['internal_candidate'],gate['protection_specific'])
table('independent_overall_metrics.csv',deltas);table('independent_per_class_metrics.csv',classrows);table('internal_changed_cases.csv',casebook)
assert all(sha(Path(k))==v for k,v in READS.items())
receipt=dict(state='PASS_ENDPOINT_SOURCE_METRICS_AND_COUNTS_REPRODUCTION',source_SHA256=READS,checkpoint_checks=checkpoint_checks,terminal_logits_reproduced_bitwise=True,max_metric_difference=maxdiff,fit_stats=all_stats['fit488'],internal_stats=all_stats['internal122'],gate_reproduced=True,model_forward_calls=forward_calls,backward_calls=0,training_updates=0,internal122_reused_development_not_independent=True,DEV79=False,Test=False,elapsed_seconds=time.monotonic()-T)
with (O/'independent_verification.json').open('x',encoding='utf-8') as q:json.dump(receipt,q,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({k:v for k,v in receipt.items() if k not in ['source_SHA256']},ensure_ascii=False,indent=2))
