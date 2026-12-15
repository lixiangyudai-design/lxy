"""Four pre-fixed local CPU linear probes; original EI is never instantiated."""
from pathlib import Path
import csv,hashlib,importlib.util,json,time,traceback
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;ROOT=H.parent.parent
READS={};START=time.monotonic();STAGE='source'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
    READS[str(p)]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,obj):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metric(z,y):return EVALUATE(z,y)['metrics']['softmax']
def count(z,y):return int((z.argmax(1)==y).sum())
def standardize(x,fit):
    mean=x[fit].astype(np.float64).mean(0);sd=x[fit].astype(np.float64).std(0);sd=np.where(sd<1e-8,1.,sd)
    return ((x.astype(np.float64)-mean)/sd).astype(np.float32),mean,sd
def row(arm,split,z,y,baseline):
    m=metric(z,y);pred=z.argmax(1);old=baseline.argmax(1)
    return dict(arm=arm,split=split,N=len(y),correct=count(z,y),mAP=m['mAP'],mAUC=m['mAUC'],mS2=m['mS2'],MacroPrecision=m['Precision'],MacroRecall=m['Recall'],MacroF1=m['F1'],Accuracy=m['accuracy'],
        fixes=int(((pred==y)&(old!=y)).sum()),new_errors=int(((pred!=y)&(old==y)).sum()),
        no_amd_recall=m['recall'][0],dry_recall=m['recall'][1],pcv_recall=m['recall'][2],wet_recall=m['recall'][3])

def main():
    global STAGE,EVALUATE
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    save('probe_started.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),device='cpu',steps_per_arm=200,arms=4))
    p=read(H/'probe_protocol.json');assert p['optimizer']['steps']==200 and len(p['arms'])==4
    receipt=read(H/'verified_download/completed.json');exitcode=read(H/'verified_download/pipeline_exit.json')
    frozen=read(H/'verified_download/frozen_state.json')
    assert receipt['state']=='completed' and exitcode['exit_code']==0
    assert receipt['original_state_unchanged'] and receipt['all79_original_logits_exact'] and receipt['all_train_val_CLS_exact']
    assert frozen['before']==frozen['after']==p['preserved_model_state']
    split=read(H/'split_locked.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
    assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
    data={}
    for s in ['train','val']:
        path=H/f'verified_download/{s}_local_response.npz';assert sha(path)==receipt['outputs'][s]['sha256']
        data[s]=arr(path);ref=arr(H/f'{s}_baseline_reference.npz')
        for key in ref:assert np.array_equal(data[s][key],ref[key]),key
    tr,va=data['train'],data['val'];assert tr['ids'][fit].tolist()==split['fit_ids'] and tr['ids'][hold].tolist()==split['holdout_ids']
    assert not set(tr['ids'])&set(va['ids']);assert count(va['baseline_logits'],va['labels'])==70
    paired={}
    for s,digest in [('train','9690ce8455fc287bc7757ad3e5950446294e9e68304145c2ac3fde1666dcc954'),('val','e86c8ef2912a3ccfa564c3ee407798e5ea4224b579a1b848532329a65461b94f')]:
        path=ROOT/f'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_{s}_CLS.npz';assert sha(path)==digest
        paired[s]=arr(path);assert all(np.array_equal(paired[s][k],data[s][k]) for k in ['ids','labels'])
        assert np.array_equal(paired[s]['candidate_counts'],data[s]['counts'])
    metric_source=ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'
    READS[str(metric_source)]=sha(metric_source);assert sha(metric_source)=='8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'
    spec=importlib.util.spec_from_file_location('single_label_metrics',metric_source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);EVALUATE=module.evaluate
    raw_cls={s:np.concatenate([paired[s]['cfp'],paired[s]['oct_mean']],1) for s in ['train','val']}
    cls,cm,cs=standardize(raw_cls['train'],fit);local,lm,ls=standardize(tr['local_response'],fit)
    assert tr['local_response'].shape==(610,28) and va['local_response'].shape==(79,28)
    assert np.isfinite(cls).all() and np.isfinite(local).all()
    rng=np.random.default_rng(20261106);perm=np.arange(610)
    perm[fit]=rng.permutation(fit);perm[hold]=rng.permutation(hold);pv=rng.permutation(79)
    assert set(perm[fit])==set(fit) and set(perm[hold])==set(hold)
    means=np.array(list(range(4))+list(range(14,18)))
    features={'CLS':cls,'CLS_PATCH_MEAN':np.concatenate([cls,local[:,means]],1),
        'CLS_LOCAL':np.concatenate([cls,local],1),'CLS_SHUFFLED_LOCAL':np.concatenate([cls,local[perm]],1)}
    models={};init={}
    for arm,x in features.items():
        model=nn.Linear(x.shape[1],4);nn.init.zeros_(model.weight);nn.init.zeros_(model.bias)
        assert sum(v.numel() for v in model.parameters())==p['arms'][arm]['parameters']
        with torch.no_grad():out=torch.from_numpy(tr['baseline_logits'])+model(torch.from_numpy(x))
        assert torch.equal(out,torch.from_numpy(tr['baseline_logits']))
        # At zero parameters no candidate endpoint is evaluated on the79.
        with torch.no_grad():zero=nn.Linear(x.shape[1],4);zero.weight.copy_(model.weight);zero.bias.copy_(model.bias);identity=torch.from_numpy(va['baseline_logits'])+zero(torch.zeros(79,x.shape[1]))
        assert torch.equal(identity,torch.from_numpy(va['baseline_logits']))
        init[arm]=dict(parameters=sum(v.numel() for v in model.parameters()),train610_identity=True,dev79_zero_identity=True,max_abs_logit_difference=0.)
        models[arm]=model
    save('probe_initialization.json',init)
    counts=np.bincount(tr['labels'][fit],minlength=4);assert counts.tolist()==[124,15,115,234]
    weights=torch.tensor(len(fit)/(4*counts),dtype=torch.float32);y=torch.from_numpy(tr['labels']);base=torch.from_numpy(tr['baseline_logits'])
    save('probe_input_manifest.json',dict(files=READS,fit_class_counts=counts.tolist(),class_weights=weights.tolist(),fit_only_normalization=True,permutation_seed=20261106,algebraic_redundancy='Centered four class directions have rank<=3;14 stored statistics are not14 independent measurements',no_original_model_instantiated=True))
    STAGE='four_fixed_CPU_diagnostic_fits';history=[];predictions={};gradients=[];start_losses=[]
    for arm,model in models.items():
        x=torch.from_numpy(features[arm]);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
        for step in range(1,201):
            opt.zero_grad(set_to_none=True);z=base[fit]+model(x[fit]);loss=F.cross_entropy(z,y[fit],weight=weights)
            assert torch.isfinite(loss);loss.backward();gn=0.
            for name,v in model.named_parameters():
                assert v.grad is not None and torch.isfinite(v.grad).all();gn+=float(v.grad.square().sum())
                if step==1:gradients.append(dict(arm=arm,parameter=name,finite=True,norm=float(v.grad.norm())))
            assert gn>0
            if step==1:start_losses.append(float(loss.detach()))
            opt.step();history.append(dict(arm=arm,step=step,balanced_CE=float(loss.detach()),gradient_norm=gn**.5))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():predictions[arm]=(base+model(x)).numpy()
        assert all(v.grad is None for v in model.parameters())
    assert max(start_losses)==min(start_losses)
    records=[];all_metrics={};perclass=[]
    refs={'CURRENT_BASELINE':tr['baseline_logits'],**predictions}
    for split_name,ix in [('fit488',fit),('internal_development122',hold)]:
        all_metrics[split_name]={}
        for arm,z in refs.items():
            m=metric(z[ix],tr['labels'][ix]);all_metrics[split_name][arm]=m
            records.append(row(arm,split_name,z[ix],tr['labels'][ix],tr['baseline_logits'][ix]))
            for c,name in enumerate(module.CLASS_NAMES):perclass.append(dict(arm=arm,split=split_name,category=name,N=m['class_support'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c]))
    m=all_metrics['internal_development122'];main_metric=m['CLS_LOCAL'];comparators=['CURRENT_BASELINE','CLS','CLS_PATCH_MEAN','CLS_SHUFFLED_LOCAL']
    hcount={arm:count(z[hold],tr['labels'][hold]) for arm,z in refs.items()}
    checks=dict(correct_strictly_above_all=all(hcount['CLS_LOCAL']>hcount[a] for a in comparators),
        MacroF1_strictly_above_all=all(main_metric['F1']>m[a]['F1'] for a in comparators),
        mAP_at_least_baseline=main_metric['mAP']>=m['CURRENT_BASELINE']['mAP'],mS2_at_least_baseline=main_metric['mS2']>=m['CURRENT_BASELINE']['mS2'],
        all_class_recalls_protected=all(a>=b for a,b in zip(main_metric['recall'],m['CURRENT_BASELINE']['recall'])))
    gate=all(checks.values());save('internal_gate.json',dict(passed=gate,checks=checks,correct_counts=hcount,rule='pre-fixed protocol; no best-step selection',candidate79_evaluation='PERMITTED_ONCE' if gate else 'NOT_RUN'))
    dev_result={}
    if gate:
        STAGE='one_pre_fixed_development79_evaluation'
        cv=((raw_cls['val'].astype(np.float64)-cm)/cs).astype(np.float32);lv=((va['local_response'].astype(np.float64)-lm)/ls).astype(np.float32)
        vx={'CLS':cv,'CLS_PATCH_MEAN':np.concatenate([cv,lv[:,means]],1),'CLS_LOCAL':np.concatenate([cv,lv],1),'CLS_SHUFFLED_LOCAL':np.concatenate([cv,lv[pv]],1)}
        dev_result['CURRENT_BASELINE']=va['baseline_logits']
        with torch.no_grad():
            for arm,model in models.items():dev_result[arm]=(torch.from_numpy(va['baseline_logits'])+model(torch.from_numpy(vx[arm]))).numpy()
        all_metrics['development79']={}
        for arm,z in dev_result.items():
            mm=metric(z,va['labels']);all_metrics['development79'][arm]=mm
            records.append(row(arm,'development79',z,va['labels'],va['baseline_logits']))
            for c,name in enumerate(module.CLASS_NAMES):perclass.append(dict(arm=arm,split='development79',category=name,N=mm['class_support'][c],AP=mm['class_AP'][c],AUC=mm['class_AUC'][c],Precision=mm['class_precision'][c],Recall=mm['recall'][c],F1=mm['class_F1'][c]))
    checkpoint=dict(models={k:v.state_dict() for k,v in models.items()},normalization=dict(CLS_mean=torch.from_numpy(cm),CLS_std=torch.from_numpy(cs),local_mean=torch.from_numpy(lm),local_std=torch.from_numpy(ls)),steps=200,fit_indices=fit.tolist(),holdout_indices=hold.tolist(),protocol_sha256=sha(H/'probe_protocol.json'))
    assert not (H/'diagnostic_heads0200.pt').exists();torch.save(checkpoint,H/'diagnostic_heads0200.pt')
    with (H/'probe_train_source_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tr['labels'],fit_indices=fit,holdout_indices=hold,baseline_logits=tr['baseline_logits'],local_permutation=perm,val_permutation=pv,**predictions)
    if gate:
        with (H/'probe_dev79_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=va['ids'],labels=va['labels'],**dev_result)
    table('probe_metrics.csv',records);table('probe_per_class.csv',perclass);table('training_loss.csv',history);table('initial_gradients.csv',gradients)
    changes=[]
    for i in hold:
        true=int(tr['labels'][i]);bp=int(tr['baseline_logits'][i].argmax());r=dict(record_id=str(tr['ids'][i]),true_class=module.CLASS_NAMES[true],OCT_count=int(tr['counts'][i]),baseline_prediction=module.CLASS_NAMES[bp],baseline_correct=bp==true)
        for arm,z in predictions.items():
            ap=int(z[i].argmax());r[arm+'_prediction']=module.CLASS_NAMES[ap];r[arm+'_fix']=ap==true and bp!=true;r[arm+'_new_error']=ap!=true and bp==true
        changes.append(r)
    table('internal122_sample_changes.csv',changes);save('full_metrics_and_confusions.json',all_metrics)
    assert all(sha(k)==v for k,v in READS.items())
    save('probe_completed.json',dict(state='completed',time=datetime.now(timezone(timedelta(hours=8))).isoformat(),seconds=time.monotonic()-START,
        internal_gate_passed=gate,internal_correct_counts=hcount,candidate79_evaluated=gate,parameters=init,
        inputs_unchanged=True,original_model_updates=0,CPU_head_updates_each=200,arms=4,total_CPU_head_updates=800,
        checkpoint_sha256=sha(H/'diagnostic_heads0200.pt'),no_Test=True,scope='Readout diagnostic, upstream train-influenced internal development only',
        next='STOP; no automatic module integration, tuning or extension'))
    print(json.dumps(dict(state='completed',internal_correct_counts=hcount,internal_gate_passed=gate,candidate79_evaluated=gate,seconds=time.monotonic()-START)))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('probe_failed.json',dict(stage=STAGE,error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-START,next='STOP_NO_AUTOMATIC_RETRY'));raise
