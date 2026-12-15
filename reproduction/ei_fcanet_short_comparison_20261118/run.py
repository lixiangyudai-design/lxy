"""One authorized two-arm147 experiment, frozen EI, only gate updates; no Test."""
from pathlib import Path
import os,sys,json,time,csv,hashlib,copy,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
S=ROOT/'reproduction/ei_correction_calibration_protocol_20261118'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(S))
from run_chain import read,sha,state_hash,seed,config,checkpoint
from gate import OCTFrequencyGate
def save(name,value):
    p=H/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    assert rows
    with (H/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def emit(v):print(json.dumps(v,ensure_ascii=True),flush=True)
def bitwise(a,b,name):
    import numpy as np
    import torch
    x=a.detach().float().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    y=b.detach().float().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),name
    d=float(np.max(np.abs(x-y)));assert np.array_equal(x,y),(name,d)
    return d

def verify_sources(p):
    lock=read(S/'execution_lock.json');assert sha(S/'execution_lock.json')==p['source_execution_lock_SHA256']
    hashes={}
    for rel,digest in lock['source_SHA256'].items():
        hashes[str(ROOT/rel)]=sha(ROOT/rel);assert hashes[str(ROOT/rel)]==digest,rel
    for q,digest in [(H/'gate.py',p['gate_source_SHA256']),(H/'FcaNet_layer.py',p['author_source_SHA256']),
        (S/'split_execution.json',p['source_split_SHA256']),
        (S/'collections/upstream_balance/anno.txt',p['fit']['balanced_annotation_SHA256']),
        (Path('/root/ei_full_cls_train390_readout_20261118/train390_outputs.npz'),p['train_reference_SHA256']),
        (S/'calibration97_outputs.npz',p['calibration_reference_SHA256']),(checkpoint('EI'),p['source_checkpoint_SHA256'])]:
        hashes[str(q)]=sha(q);assert hashes[str(q)]==digest,str(q)
    return hashes

def export_scope(model,p,scope,collection,role,reference_path):
    import torch,numpy as np
    from data import build_dataloader
    from data.dataset import read_rgb_image
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    cfg=config('EI',read(S/'runtime_verified.json'));tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],collection,str(S/'mapping.json'),False)
    ref=dict(np.load(reference_path,allow_pickle=False));split=read(S/'split_execution.json')
    assert [r for r,c in loader.dataset.lst]==ref['ids'].tolist()==split[role]
    n=len(ref['ids']);counts=ref['counts'].astype(int);offset=np.r_[0,np.cumsum(counts)]
    allowed=set(split[role]);assert n==({'fit390':390,'calibration97':97}[scope])
    assert not allowed&set(split['development_ids']+split['quarantine_ids'])
    if scope=='fit390':assert not allowed&set(split['calibration_ids'])
    tokenfile=H/(scope+'_tokens.npy');assert not tokenfile.exists()
    array=np.lib.format.open_memmap(tokenfile,mode='w+',dtype=np.float32,shape=(int(offset[-1]),1030,768))
    seen=np.zeros(int(offset[-1]),dtype=bool);cap={'tokens':None}
    def capture(module,args):
        t=args[0];assert t.shape[1:]==(1030,768) and t.dtype==torch.float32,(t.shape,t.dtype)
        cap['tokens']=t.detach().cpu().numpy().copy()
    hook=model.second_backbones['1'].backbone.blocks[-1].register_forward_pre_hook(capture)
    position=0;begin=time.monotonic();cachechecks=0
    try:
        with torch.inference_mode(),controlled_readout(model) as ctx:
            for ids,xs,y in loader:
                size=len(ids);ix=np.arange(position,position+size)
                assert list(ids)==ref['ids'][ix].tolist() and set(ids)<=allowed
                assert y.tolist()==ref['labels'][ix].tolist()
                x={k:v.float().contiguous().cuda() for k,v in xs.items()}
                base,cls0,prompt0=frozen_forward(model,x,ctx);tokens=cap['tokens']
                bitwise(base[0],ref['single'][ix],scope+' original single');cachechecks+=1
                paths=[sorted(r.split(',')[1].split()) for r in ids]
                bags=[[cls0['1'][i].clone()] for i in range(size)]
                for j,index in enumerate(ix):
                    assert len(paths[j])==counts[index]
                    array[offset[index]]=tokens[j];seen[offset[index]]=True
                for slot in range(1,max(map(len,paths))):
                    images=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                    image=torch.from_numpy(np.stack(images)).float().contiguous().cuda();assert image.stride()==x[1].stride()
                    extra,cls,pr=frozen_forward(model,{0:x[0],1:image},ctx,anchor=x[1]);tokens=cap['tokens']
                    assert torch.equal(extra[2][0],base[2][0]) and torch.equal(cls['0'],cls0['0'])
                    assert all(torch.equal(pr[k],prompt0[k]) for k in pr)
                    for j,index in enumerate(ix):
                        if slot<len(paths[j]):
                            array[offset[index]+slot]=tokens[j];seen[offset[index]+slot]=True
                            bags[j].append(cls['1'][j].clone())
                pooled=torch.stack([torch.stack(bag).mean(0) for bag in bags])
                mean,mcls,mpr=frozen_forward(model,x,ctx,pooled=pooled)
                for key,value in [('mean',mean[0]),('CFP',mean[2][0]),('OCT_mean',mean[2][1]),('route',mean[3]),('CFP_CLS',mcls['0']),('OCT_mean_CLS',pooled)]:
                    bitwise(value,ref[key][ix],scope+' '+key);cachechecks+=1
                assert all(torch.equal(mpr[k],prompt0[k]) for k in mpr)
                position+=size
                if position%64==0 or position==n:emit(dict(stage='cache',scope=scope,records=position,N=n,seconds=time.monotonic()-begin))
        assert position==n and seen.all();array.flush();del array
    finally:hook.remove()
    payload={k:ref[k] for k in ['ids','labels','counts','CFP','CFP_CLS','mean','single','OCT_mean','route','OCT_mean_CLS']}
    payload['offsets']=offset
    with (H/(scope+'_metadata.npz')).open('xb') as f:np.savez_compressed(f,**payload)
    receipt=dict(scope=scope,N=n,views=int(offset[-1]),token_shape=[int(offset[-1]),1030,768],dtype='float32',
        source_checkpoint_SHA256=p['source_checkpoint_SHA256'],reference_SHA256=sha(reference_path),
        tokens_SHA256=sha(tokenfile),metadata_SHA256=sha(H/(scope+'_metadata.npz')),
        cached_native_comparisons=cachechecks,all_max_abs_difference=0,seconds=time.monotonic()-begin,updates=0)
    save(scope+'_cache_completed.json',receipt)
    return loader,ref

class CachedTail:
    def __init__(self,model,scope):
        import numpy as np
        self.model=model;self.scope=scope
        self.meta=dict(np.load(H/(scope+'_metadata.npz'),allow_pickle=False))
        self.tokens=np.load(H/(scope+'_tokens.npy'),mmap_mode='r',allow_pickle=False)
        assert self.tokens.shape[1:]==(1030,768)

    def forward(self,gate,indices):
        import torch,numpy as np
        ix=np.asarray(indices,dtype=int);m=self.meta;counts=m['counts'][ix];bags=[[] for _ in ix]
        backbone=self.model.second_backbones['1'].backbone
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for slot in range(int(counts.max())):
                at=m['offsets'][ix]+np.where(slot<counts,slot,0)
                x=torch.from_numpy(np.array(self.tokens[at],copy=True)).cuda()
                if gate is not None:
                    new=gate(x[:,5:1029]);x=torch.cat([x[:,:5],new,x[:,1029:]],dim=1)
                x=backbone.blocks[-1](x);cls=backbone.norm(x)[:,0]
                for j,count in enumerate(counts):
                    if slot<count:bags[j].append(cls[j])
            pooled=torch.stack([torch.stack(bag).mean(0) for bag in bags])
            octscore=self.model.second_backbones['1'].fc(pooled)
            cfpcls=torch.from_numpy(m['CFP_CLS'][ix].copy()).cuda()
            cfpscore=torch.from_numpy(m['CFP'][ix].copy()).cuda().to(octscore.dtype)
            route=self.model.route(torch.cat([cfpcls,pooled],dim=1).detach())
            route=torch.softmax(route,dim=1)
            final=(torch.stack([cfpscore,octscore],dim=1).detach()*route.unsqueeze(-1)).sum(1)
        return dict(final=final,OCT=octscore,route=route,pooled=pooled)

def evaluate_tail(tail,gate,exact=False):
    import torch,numpy as np
    from torch.nn import functional as F
    parts={k:[] for k in ['final','OCT','route','pooled']};loss=0.;n=len(tail.meta['ids'])
    with torch.no_grad():
        for start in range(0,n,8):
            indices=np.arange(start,min(n,start+8));out=tail.forward(gate,indices)
            y=torch.from_numpy(tail.meta['labels'][indices]).long().cuda()
            loss+=float(F.cross_entropy(out['OCT'].float(),y,reduction='sum'))
            for key,value in out.items():
                assert torch.isfinite(value).all(),(tail.scope,key)
                parts[key].append(value.float().cpu().numpy())
    result={key:np.concatenate(v) for key,v in parts.items()}
    if exact:
        for key,reference in [('final','mean'),('OCT','OCT_mean'),('route','route'),('pooled','OCT_mean_CLS')]:
            bitwise(result[key],tail.meta[reference],tail.scope+' cached tail '+key)
    result['OCT_CE']=loss/n
    return result

def full_forward_check(model,gate,loader,tail,indices):
    import torch,numpy as np
    from torch.utils.data._utils.collate import default_collate
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import collect_bags,controlled_readout
    ids,xs,y=default_collate([loader.dataset[int(i)] for i in indices]);x={k:v.float().contiguous().cuda() for k,v in xs.items()}
    def hook(module,args):
        z=args[0];return (torch.cat([z[:,:5],gate(z[:,5:1029]),z[:,1029:]],dim=1),)+args[1:]
    handle=model.second_backbones['1'].backbone.blocks[-1].register_forward_pre_hook(hook)
    try:
        with torch.inference_mode(),controlled_readout(model) as ctx:
            single,mean,bags,c0,prompt=collect_bags(model,loader,ids,x,ctx)
    finally:handle.remove()
    with torch.no_grad():cached=tail.forward(gate,indices)
    for key,value in [('final',mean[0]),('OCT',mean[2][1]),('route',mean[3])]:bitwise(cached[key],value,'trained full/cache '+key)
    return dict(indices=list(map(int,indices)),ids=list(ids),max_abs_difference=0,bitwise=True)

def main():
    import torch,numpy as np,subprocess,shutil
    from torch.nn import functional as F
    from nets import build_model
    from nets.optimizer import Optimizer
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
    p=read(H/'protocol_locked.json');seed();begin=time.monotonic()
    assert not (H/'started.json').exists(),'No automatic second run'
    save('started.json',dict(pid=os.getpid(),time_unix=time.time(),two_variants=p['variants'],updates_per_variant=147,Test=False))
    assert shutil.disk_usage(H).free>5*1024**3
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True).strip()
    sources=verify_sources(p);split=read(S/'split_execution.json')
    assert not set(split['upstream_ids'])&set(split['calibration_ids']+split['development_ids']+split['quarantine_ids'])
    cfg=config('EI',read(S/'runtime_verified.json'));tp=copy.deepcopy(cfg['training_params'])
    model=build_model(tp['net'],tp,False,'mmc',0).model
    model.load_state_dict(torch.load(checkpoint('EI'),map_location='cpu',weights_only=True),strict=True)
    model.cuda().eval().requires_grad_(False);before=state_hash(model)
    assert before==p['source_state_SHA256'] and not hasattr(model,'smsa_adapters')
    torch.cuda.reset_peak_memory_stats()
    trainloader,trref=export_scope(model,p,'fit390','upstream_unique','upstream_ids',Path('/root/ei_full_cls_train390_readout_20261118/train390_outputs.npz'))
    _,caref=export_scope(model,p,'calibration97','calibration97','calibration_ids',S/'calibration97_outputs.npz')
    assert state_hash(model)==before
    train=CachedTail(model,'fit390');cal=CachedTail(model,'calibration97')
    # Gate-free tail must match every native cached scalar before any optimizer is created.
    baseline_train=evaluate_tail(train,None,exact=True);baseline_cal=evaluate_tail(cal,None,exact=True)
    save('prefix_and_native_tail_equivalence.json',dict(status='PASS',train=390,calibration=97,max_abs_difference=0,updates=0))
    labels={name:idx for idx,name in enumerate(CLASS_NAMES)}
    balanced=[line.rsplit('\t',1) for line in (S/'collections/upstream_balance/anno.txt').read_text().splitlines() if line.strip()]
    id_to_index={rid:i for i,rid in enumerate(train.meta['ids'])}
    assert len(balanced)==748 and set(rid for rid,c in balanced)==set(split['upstream_ids'])
    row_indices=[]
    for rid,c in balanced:
        i=id_to_index[rid];assert labels[c]==int(train.meta['labels'][i]);row_indices.append(i)
    assert np.bincount([labels[c] for rid,c in balanced],minlength=4).tolist()==[187]*4
    generator=torch.Generator().manual_seed(0);schedule=[]
    while len(schedule)<147:
        order=torch.randperm(748,generator=generator).tolist()
        for at in range(0,748,8):
            schedule.append([row_indices[j] for j in order[at:at+8]])
            if len(schedule)==147:break
    save('fixed_training_batches.json',dict(seed=0,balanced_record_indices=schedule,
        batch_sizes=[len(v) for v in schedule],training_IDs=[str(i) for i in train.meta['ids']]))
    allmetrics=[];perclass=[];perrecord=[];init_parameters=None;frozenchecks={};terminalchecks={}
    # Prespecified mixed training subset, only for full/cache forward identity, never selection.
    mixed=[]
    for c in range(4):
        ix=np.flatnonzero((train.meta['labels']==c)&(train.meta['counts']>1))
        if len(ix)<2:ix=np.flatnonzero(train.meta['labels']==c)
        mixed.extend(ix[:2].tolist())
    baseline_pred=caref['mean'].argmax(1);baseline_ok=baseline_pred==caref['labels']
    outputs={'native_mean':dict(final=caref['mean'],OCT=caref['OCT_mean'],route=caref['route'],pooled=caref['OCT_mean_CLS'],OCT_CE=baseline_cal['OCT_CE'])}
    for variant in p['variants']:
        name=variant['name'];method=variant['frequency'];folder=H/name;folder.mkdir()
        gate=OCTFrequencyGate(method).cuda().eval()
        assert sum(v.numel() for v in gate.parameters())==73728
        if init_parameters is None:init_parameters={n:v.detach().clone() for n,v in gate.named_parameters()}
        else:assert all(torch.equal(v,init_parameters[n]) for n,v in gate.named_parameters())
        initial_hash=state_hash(gate);buffer_before=state_hash(gate,lambda n:n in dict(gate.named_buffers()))
        initial=evaluate_tail(cal,gate,exact=True)
        save(name+'/step0_equivalence.json',dict(pass_bitwise=True,records=97,max_abs_difference=0,gate_initial_SHA256=initial_hash,optimizer_created=False))
        with (folder/'step0000_predictions.npz').open('xb') as f:np.savez_compressed(f,ids=cal.meta['ids'],labels=cal.meta['labels'],**initial)
        # No original model parameters are registered in this optimizer.
        opt=Optimizer([gate],copy.deepcopy(tp));assert {id(v) for g in opt.optim.param_groups for v in g['params']}=={id(v) for v in gate.parameters()}
        gate.train();training_start=time.monotonic();first_inner_nonzero=None;last_nonzero=0
        with (folder/'training_loss.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['step','batch_N','loss','lr_before','first_FC_gradient_norm','last_FC_gradient_norm','gain_min','gain_max','elapsed_seconds']);writer.writeheader()
            for step,indices in enumerate(schedule,1):
                assert all(str(train.meta['ids'][i]) in set(split['upstream_ids']) for i in indices)
                opt.z_grad();out=train.forward(gate,indices)
                y=torch.from_numpy(train.meta['labels'][indices]).long().cuda()
                loss=F.cross_entropy(out['OCT'].float(),y)*float(p['fit']['loss_weight'])
                assert torch.isfinite(loss) and loss.requires_grad
                loss.backward()
                grads=[v.grad for v in gate.parameters()]
                assert all(g is not None and torch.isfinite(g).all() for g in grads)
                norms=[float(g.float().norm()) for g in grads]
                assert norms[1]>0,'Last FC unexpectedly has no gradient'
                if norms[0]>0 and first_inner_nonzero is None:first_inner_nonzero=step
                if norms[0]>0:last_nonzero=step
                if step>=10:assert first_inner_nonzero is not None and step-last_nonzero<10,'Unexpected persistent inner zero gradients'
                assert all(v.grad is None and not v.requires_grad for v in model.parameters())
                assert all(not m.training for m in model.modules())
                lr=opt.get_lr();opt.g_step();opt.update_lr()
                assert all(torch.isfinite(v).all() for v in gate.parameters())
                assert torch.isfinite(out['route']).all()
                writer.writerow(dict(step=step,batch_N=len(indices),loss=float(loss.detach()),lr_before=lr,
                    first_FC_gradient_norm=norms[0],last_FC_gradient_norm=norms[1],gain_min=gate.last_metadata['gain_min'],gain_max=gate.last_metadata['gain_max'],elapsed_seconds=time.monotonic()-training_start))
                if step==1 or step%25==0 or step==147:
                    f.flush();emit(dict(stage='training',variant=name,step=step,loss=float(loss.detach()),seconds=time.monotonic()-training_start))
        gate.zero_grad(set_to_none=True);gate.eval()
        assert first_inner_nonzero is not None and state_hash(gate)!=initial_hash
        assert state_hash(gate,lambda n:n in dict(gate.named_buffers()))==buffer_before
        terminal=evaluate_tail(cal,gate);outputs[name]=terminal
        terminalchecks[name]=full_forward_check(model,gate,trainloader,train,mixed)
        assert state_hash(model)==before
        cp=folder/'gate_step0147.pt';torch.save(gate.state_dict(),cp)
        with (folder/'step0147_predictions.npz').open('xb') as f:np.savez_compressed(f,ids=cal.meta['ids'],labels=cal.meta['labels'],**terminal)
        frozenchecks[name]=dict(updates=147,original_state_SHA256=before,original_state_unchanged=True,
            original_gradients_none=True,all_original_eval=True,DCT_buffer_unchanged=True,
            first_inner_nonzero_gradient_step=first_inner_nonzero,gate_initial_SHA256=initial_hash,gate_terminal_state_SHA256=state_hash(gate),
            checkpoint_SHA256=sha(cp),training_seconds=time.monotonic()-training_start)
        # Only steps0 and147 are evaluated; neither is used for checkpoint selection.
        for stepno,values in [(0,initial),(147,terminal)]:
            m=evaluate(values['final'],cal.meta['labels'])['metrics']['softmax'];pred=values['final'].argmax(1);ok=pred==cal.meta['labels']
            allmetrics.append(dict(condition=name,step=stepno,N=97,correct=int(ok.sum()),corrections=int((ok&~baseline_ok).sum()),new_errors=int((~ok&baseline_ok).sum()),OCT_auxiliary_CE=values['OCT_CE'],
                **{k:m[k] for k in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']}))
    for name,values in outputs.items():
        m=evaluate(values['final'],cal.meta['labels'])['metrics']['softmax'];pred=values['final'].argmax(1);ok=pred==cal.meta['labels']
        if name=='native_mean':allmetrics.insert(0,dict(condition=name,step=0,N=97,correct=int(ok.sum()),corrections=0,new_errors=0,OCT_auxiliary_CE=values['OCT_CE'],**{k:m[k] for k in ['accuracy','mAP','mAUC','mS2','Precision','Recall','F1']}))
        for c,clsname in enumerate(CLASS_NAMES):
            mask=cal.meta['labels']==c
            perclass.append(dict(condition=name,class_name=clsname,support=m['class_support'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],confusion_row=json.dumps(m['confusion_matrix'][c]),
                corrections=int((mask&ok&~baseline_ok).sum()),new_errors=int((mask&~ok&baseline_ok).sum())))
    for i,rid in enumerate(cal.meta['ids']):
        y=int(cal.meta['labels'][i]);row=dict(record_id=str(rid),true_class=CLASS_NAMES[y],K=int(cal.meta['counts'][i]))
        for name,values in outputs.items():
            sc=values['final'][i].astype(np.float64);pr=np.exp(sc-sc.max());pr/=pr.sum();pred=int(sc.argmax())
            row[name+'_prediction']=CLASS_NAMES[pred];row[name+'_logits']=json.dumps(sc.tolist());row[name+'_probabilities']=json.dumps(pr.tolist())
            row[name+'_route']=json.dumps(values['route'][i].tolist());row[name+'_change']='CORRECTED' if pred==y and not baseline_ok[i] else 'NEW_ERROR' if pred!=y and baseline_ok[i] else 'UNCHANGED_CORRECT' if pred==y else 'STILL_ERROR'
        perrecord.append(row)
    table('metrics.csv',allmetrics);table('per_class_metrics.csv',perclass);table('per_sample_changes.csv',perrecord)
    assert state_hash(model)==before and all(sha(Path(q))==digest for q,digest in sources.items())
    save('freeze_checks.json',frozenchecks);save('trained_full_vs_cached_forward.json',terminalchecks)
    save('completed.json',dict(status='COMPLETE_TWO_FIXED_ARMS_STOPPED',steps_per_arm=147,unique_train=390,balanced_rows=748,calibration=97,
        metrics=allmetrics,source_checkpoint_SHA256=p['source_checkpoint_SHA256'],source_state_SHA256=before,
        input_SHA256=sources,original_parameters_buffers_unchanged=True,no_97_labels_in_training=True,
        step0_exact=True,trained_full_cache_exact=True,development122=False,Test=False,
        elapsed_seconds=time.monotonic()-begin,GPU=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        output_SHA256={name:sha(H/name) for name in ['metrics.csv','per_class_metrics.csv','per_sample_changes.csv','freeze_checks.json','trained_full_vs_cached_forward.json']}))
    emit(dict(status='COMPLETE_STOPPED',seconds=time.monotonic()-begin))

if __name__=='__main__':
    try:main()
    except Exception:
        save('failed.json',dict(traceback=traceback.format_exc(),no_automatic_retry=True));raise
