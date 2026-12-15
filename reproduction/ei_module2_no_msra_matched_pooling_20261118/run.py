"""One pre-locked cached-feature pair, 200 steps each. No encoder/Test access."""
from pathlib import Path
import sys,json,hashlib,time,csv,importlib.util,traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'reproduction/ei_module2_no_msra_precheck_20261118'))
from class_evidence_pool import ClassEvidenceResidualPool,frozen_fusion

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,obj):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state_hash(m):
    h=hashlib.sha256()
    for n,q in m.state_dict().items():h.update(n.encode());h.update(q.detach().contiguous().numpy().tobytes())
    return h.hexdigest()
def load_module(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def main():
    start=time.monotonic();p=read(HERE/'protocol_locked.json')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    for rel,digest in p['input_SHA256'].items():assert sha(ROOT/rel)==digest,rel
    assert p['updates_each']==200 and p['evaluation_steps']==[0,200]
    tr=dict(np.load(ROOT/p['train_cache'],allow_pickle=False));dv=dict(np.load(ROOT/p['dev_cache'],allow_pickle=False))
    # Only same-source, no-MSRA arrays. Other historical experiments are not inputs.
    source=read(ROOT/'reproduction/ei_module2_no_msra_precheck_20261118/verified_download/precheck.json')
    devreceipt=read(ROOT/'reproduction/ei_no_msra_frozen_aggregation_20261116/completed.json')
    assert source['checkpoint_SHA256']==devreceipt['source_checkpoint_SHA256']==p['checkpoint_SHA256']
    assert source['model_state_before']==devreceipt['model_state_before']==p['model_state_SHA256']
    trainreceipt=read(ROOT/'reproduction/ei_module2_no_msra_precheck_20261118/verified_download/completed.json')
    assert sha(ROOT/p['train_cache'])==trainreceipt['outputs']['fit488_per_image_cache.npz']
    assert sha(ROOT/p['dev_cache'])==devreceipt['output_SHA256']
    assert not source['MSRA_enabled'] and not devreceipt['MSRA_instantiated']
    assert not set(tr['ids'])&set(dv['ids'])
    formal=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified/collections'
    mapping={'no_amd':0,'dry_amd':1,'pcv':2,'wet_amd':3}
    for z,subset,n in [(tr,'fit_unique',488),(dv,'heldout122',122)]:
        records=[line.rsplit('\t',1) for line in (formal/subset/'anno.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        assert len(z['ids'])==len(set(z['ids']))==n
        assert z['ids'].tolist()==[r for r,c in records] and z['labels'].tolist()==[mapping[c] for r,c in records]
        assert np.array_equal(np.diff(z['offsets']),z['counts'])
    def prepare(z,train):
        h=torch.from_numpy(z['features' if train else 'OCT_per_view_CLS']).clone()
        s=torch.from_numpy(z['per_image_scores' if train else 'OCT_per_view_logits']).clone()
        data=dict(h=[h[a:b] for a,b in zip(z['offsets'][:-1],z['offsets'][1:])],
                  s=[s[a:b] for a,b in zip(z['offsets'][:-1],z['offsets'][1:])],
                  sf=torch.from_numpy(z['CFP' if train else 'B_CFP']).clone(),
                  so=torch.from_numpy(z['OCT' if train else 'B_OCT']).clone(),
                  g=torch.from_numpy(z['route' if train else 'B_route']).clone(),
                  baseline=torch.from_numpy(z['mean_fused' if train else 'B_mean']).clone(),
                  y=torch.from_numpy(z['labels']).long().clone(),ids=z['ids'],counts=z['counts'])
        for i,rid in enumerate(z['ids']):
            paths=z['paths' if train else 'OCT_paths'][z['offsets'][i]:z['offsets'][i+1]]
            assert paths.tolist()==sorted(str(rid).split(',')[1].split())
        assert all(torch.isfinite(v).all() for v in [h,s,data['sf'],data['so'],data['g'],data['baseline']])
        assert not any(v.requires_grad for v in [h,s,data['sf'],data['so'],data['g']])
        return data
    train=prepare(tr,True);dev=prepare(dv,False)
    metric=load_module('fixed_single_label_metrics',ROOT/p['metrics_source'])
    sched=load_module('fixed_existing_optimizer',ROOT/'nets/optimizer.py')
    def new_pool(specific):
        with torch.random.fork_rng():
            torch.manual_seed(0);m=ClassEvidenceResidualPool()
            if not specific:
                m.output=nn.Linear(16,1,bias=False);nn.init.zeros_(m.output.weight)
        return m
    pools={'G_SHARED':new_pool(False),'C_CLASS':new_pool(True)}
    assert torch.equal(pools['G_SHARED'].hidden.weight,pools['C_CLASS'].hidden.weight)
    assert torch.equal(pools['G_SHARED'].hidden.bias,pools['C_CLASS'].hidden.bias)
    counts={k:sum(q.numel() for q in m.parameters()) for k,m in pools.items()}
    assert counts=={'G_SHARED':12320,'C_CLASS':12368}
    def forward(model,data,idx=None):
        idx=list(range(len(data['y']))) if idx is None else idx
        out=model([data['h'][i] for i in idx],[data['s'][i] for i in idx],data['so'][idx])
        pred,lossinput=frozen_fusion(data['sf'][idx],out['corrected'],data['g'][idx])
        return pred,lossinput,out
    for arm,model in pools.items():
        for name,data in [('fit488',train),('dev122',dev)]:
            with torch.no_grad():pred,_,out=forward(model,data)
            assert torch.equal(pred,data['baseline']),(arm,name,'step0 mismatch')
            assert torch.count_nonzero(out['delta'])==0
            assert all(torch.equal(a,torch.full_like(a,1/len(a))) for a in out['weights'])
    # Lock the entire common training stream before any optimizer is created.
    index={r:i for i,r in enumerate(tr['ids'])};balanced=[]
    for line in (formal/'fit_balance/anno.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        rid,c=line.rsplit('\t',1);i=index[rid];assert int(tr['labels'][i])==mapping[c];balanced.append(i)
    assert len(balanced)==936 and np.bincount(tr['labels'][balanced],minlength=4).tolist()==[234]*4
    stream=[];generator=torch.Generator().manual_seed(0)
    while len(stream)<200:
        perm=torch.randperm(len(balanced),generator=generator).tolist()
        for pos in range(0,len(perm),8):
            stream.append([balanced[i] for i in perm[pos:pos+8]])
            if len(stream)==200:break
    stream_np=np.asarray(stream,dtype=np.int64)
    with (HERE/'fixed_batch_stream.npy').open('xb') as f:np.save(f,stream_np)
    save('preflight.json',dict(state='PASS_BEFORE_OPTIMIZERS',checkpoint=p['checkpoint_SHA256'],MSRA=False,
        train_records=488,dev_records=122,params=counts,shared_hidden_exact=True,step0_all_splits_bitwise=True,
        training_stream_SHA256=sha(HERE/'fixed_batch_stream.npy'),device='cpu',dtype='FP32',
        source_train_in_sample=True,patient_independence='UNKNOWN',original_model_loaded=False))
    def metrics(logits,y):return metric.evaluate(logits,y)['metrics']['softmax']
    metric_rows=[];class_rows=[];records=[];weights_rows=[];loss_rows=[];all_metrics={}
    def summarize(name,step,logits,split,data,baseline):
        arr=logits.detach().numpy();m=metrics(arr,data['y'].numpy());pred=arr.argmax(1);base=baseline.argmax(1).numpy();y=data['y'].numpy()
        gains=int(np.sum((base!=y)&(pred==y)));harms=int(np.sum((base==y)&(pred!=y)))
        r=dict(split=split,condition=name,step=step,N=len(y),correct=int(np.sum(pred==y)),mAP=m['mAP'],mAUC=m['mAUC'],mS2=m['mS2'],Macro_Precision=m['Precision'],Macro_Recall=m['Recall'],Macro_F1=m['F1'],Accuracy=m['accuracy'],CE=float(F.cross_entropy(logits,data['y'])),corrected_vs_mean=gains,new_errors_vs_mean=harms,dry_to_wet=int(np.sum((y==1)&(pred==3))),PCV_to_wet=int(np.sum((y==2)&(pred==3))))
        metric_rows.append(r);all_metrics[f'{split}/{name}/{step}']=m
        for c,label in enumerate(p['class_order']):class_rows.append(dict(split=split,condition=name,step=step,class_name=label,support=int(m['class_support'][c]),Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
        return m
    # Original EI single is a contextual reference; no extra trained arm.
    summarize('EI_SINGLE_REFERENCE',0,torch.from_numpy(dv['A_single']), 'dev122',dev,dev['baseline'])
    summarize('MEAN_BASELINE',0,dev['baseline'],'dev122',dev,dev['baseline'])
    summarize('MEAN_BASELINE',0,train['baseline'],'fit488',train,train['baseline'])
    for arm,model in pools.items():
        initial={n:q.detach().clone() for n,q in model.state_dict().items()}
        for split,data in [('fit488',train),('dev122',dev)]:
            summarize(arm,0,data['baseline'],split,data,data['baseline'])
        optimizer=torch.optim.SGD(model.parameters(),lr=.001,momentum=.95,weight_decay=.0001)
        scheduler=sched._CosineWithWarmup(optimizer,118,5900,.0001)
        first_hidden=None;zero_multi=0;arm_start=time.monotonic()
        for step,idx in enumerate(stream,1):
            optimizer.zero_grad(set_to_none=True)
            _,logits,out=forward(model,train,idx)
            loss=F.cross_entropy(logits,train['y'][idx]);assert torch.isfinite(loss)
            loss.backward();norms={}
            for n,q in model.named_parameters():
                assert q.grad is not None and torch.isfinite(q.grad).all(),(arm,step,n)
                norms[n]=float(q.grad.norm())
            if step==1:assert norms['hidden.weight']==norms['hidden.bias']==0
            if norms['hidden.weight']>0 and first_hidden is None:first_hidden=step
            zero_multi=zero_multi+1 if any(train['counts'][i]>1 for i in idx) and norms['output.weight']==0 else 0
            assert zero_multi<10,'10 eligible batches with zero output gradient; stop for audit'
            lr=float(optimizer.param_groups[0]['lr']);optimizer.step();scheduler.step()
            assert all(torch.isfinite(q).all() for q in model.parameters())
            loss_rows.append(dict(arm=arm,step=step,loss=float(loss.detach()),lr=lr,hidden_weight_grad=norms['hidden.weight'],hidden_bias_grad=norms['hidden.bias'],output_weight_grad=norms['output.weight'],output_weight_norm=float(model.output.weight.detach().norm()),max_abs_delta=float(out['delta'].detach().abs().max()),batch_indices=json.dumps(idx)))
            if step%50==0:print(json.dumps(dict(arm=arm,step=step,loss=float(loss.detach()))),flush=True)
        assert first_hidden is not None,'Hidden layer never received a nonzero gradient'
        optimizer.zero_grad(set_to_none=True);assert all(q.grad is None for q in model.parameters())
        checkpoint=HERE/f'{arm}_step0200.pt';assert not checkpoint.exists()
        torch.save(dict(model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),scheduler_state=scheduler.state_dict(),step=200,config_SHA256=sha(HERE/'protocol_locked.json'),upstream_checkpoint_SHA256=p['checkpoint_SHA256'],device='cpu',dtype='FP32',first_nonzero_hidden_gradient_step=first_hidden),checkpoint)
        for split,data in [('fit488',train),('dev122',dev)]:
            with torch.no_grad():pred,_,out=forward(model,data)
            k1=np.flatnonzero(data['counts']==1).tolist();assert torch.equal(pred[k1],data['baseline'][k1])
            m=summarize(arm,200,pred,split,data,data['baseline'])
            # Check saved endpoint loads and independently reproduces every score.
            restored=new_pool(arm=='C_CLASS');restored.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model_state'])
            with torch.no_grad():reload_pred,_,_=forward(restored,data)
            assert torch.equal(pred,reload_pred)
            with (HERE/f'{arm}_{split}_step0200.npz').open('xb') as f:
                np.savez_compressed(f,ids=data['ids'],labels=data['y'].numpy(),logits=pred.numpy(),OCT_corrected=out['corrected'].numpy(),delta=out['delta'].numpy())
            if split=='dev122':
                a=pred.numpy();prob=np.exp(a.astype(np.float64)-a.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
                y=data['y'].numpy();b=data['baseline'].argmax(1).numpy();guess=pred.argmax(1).numpy()
                for i,rid in enumerate(data['ids']):
                    records.append(dict(arm=arm,record_id=rid,true_class=p['class_order'][y[i]],K=int(data['counts'][i]),EI_single_prediction=p['class_order'][int(dv['A_single'][i].argmax())],mean_prediction=p['class_order'][b[i]],prediction=p['class_order'][guess[i]],corrected_vs_mean=bool(b[i]!=y[i] and guess[i]==y[i]),new_error_vs_mean=bool(b[i]==y[i] and guess[i]!=y[i]),prediction_changed=bool(b[i]!=guess[i]),logits=json.dumps(a[i].tolist()),probabilities=json.dumps(prob[i].tolist()),delta=json.dumps(out['delta'][i].numpy().tolist())))
                    w=out['weights'][i].numpy();w=np.repeat(w,4,axis=1) if w.shape[1]==1 else w
                    for k in range(len(w)):weights_rows.append(dict(arm=arm,record_id=rid,slot=k,OCT_path=str(dv['OCT_paths'][dv['offsets'][i]+k]),weights_class_order=json.dumps(w[k].tolist())))
        save(f'{arm}_receipt.json',dict(steps=200,first_nonzero_hidden_gradient=first_hidden,seconds=time.monotonic()-arm_start,parameter_count=counts[arm],changed_parameters=[n for n,q in model.state_dict().items() if not torch.equal(initial[n],q)],checkpoint_SHA256=sha(checkpoint),endpoint_reload_exact=True))
    assert [r['lr'] for r in loss_rows if r['arm']=='G_SHARED']==[r['lr'] for r in loss_rows if r['arm']=='C_CLASS']
    for rel,digest in p['input_SHA256'].items():assert sha(ROOT/rel)==digest,rel
    mean=next(r for r in metric_rows if r['split']=='dev122' and r['condition']=='MEAN_BASELINE')
    shared=next(r for r in metric_rows if r['split']=='dev122' and r['condition']=='G_SHARED' and r['step']==200)
    specific=next(r for r in metric_rows if r['split']=='dev122' and r['condition']=='C_CLASS' and r['step']==200)
    m0=all_metrics['dev122/MEAN_BASELINE/0'];m1=all_metrics['dev122/G_SHARED/200'];m2=all_metrics['dev122/C_CLASS/200']
    gate=dict(correct_above_both=specific['correct']>max(mean['correct'],shared['correct']),Macro_F1_above_both=specific['Macro_F1']>max(mean['Macro_F1'],shared['Macro_F1']),mAP_no_lower_than_both=specific['mAP']>=max(mean['mAP'],shared['mAP']),all_class_recalls_protected_vs_mean=all(a>=b for a,b in zip(m2['recall'],m0['recall'])))
    csvsave('完整指标对比.csv',metric_rows);csvsave('逐类指标与混淆矩阵.csv',class_rows);csvsave('逐样本预测变化.csv',records);csvsave('逐记录实例权重.csv',weights_rows);csvsave('训练损失与梯度.csv',loss_rows)
    save('all_softmax_metrics.json',all_metrics)
    save('completed.json',dict(state='COMPLETE_STOPPED',seconds=time.monotonic()-start,training_steps_each=200,arms=2,total_optimizer_steps=400,encoder_forwards=0,MSRA=False,Test=False,no_extra_seed_or_search=True,inputs_unchanged=True,gate=gate,gate_pass=all(gate.values()),dev_rows=dict(mean=mean,shared=shared,class_specific=specific)))
    print(json.dumps(dict(state='COMPLETE_STOPPED',mean=mean,shared=shared,class_specific=specific,gate=gate),ensure_ascii=False),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save('FAILED.json',dict(traceback=traceback.format_exc(),state='STOP_DO_NOT_RERUN_OR_EXTEND'));raise
