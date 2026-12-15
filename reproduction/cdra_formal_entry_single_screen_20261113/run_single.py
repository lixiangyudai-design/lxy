"""Gate actual frozen EI entry first; one precommitted fusion-only CDRA run."""
from pathlib import Path
import csv,hashlib,json,os,sys,time,traceback,subprocess
import numpy as np
import torch
from torch.nn import functional as F
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
from cdra_entry import CDRAEntry,packed,exact
from isolated_readout import FrozenReadout
from median_readout import CenteredMedianEvidence
from single_label_metrics import evaluate
READS={};STAGE='start';UPDATES=0;OPTIMIZERS=0;START=time.monotonic();ENTRY=None


class GuardStop(RuntimeError):pass


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()


def mark(p):
    p=Path(p);READS[str(p)]=sha(p);return p


def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))


def arr(p):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def save(n,x):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def state(items):
    h=hashlib.sha256()
    for n,t in sorted(items):
        v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def finite(value,name):
    if isinstance(value,torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all():raise GuardStop('NONFINITE:'+name)
    elif isinstance(value,dict):
        for k,v in value.items():finite(v,name+'/'+str(k))
    elif isinstance(value,(list,tuple)):
        for k,v in enumerate(value):finite(v,name+'/'+str(k))


def assert_frozen(model,reference):
    for n,v in model.state_dict().items():
        if not torch.equal(v,reference[n]):raise GuardStop('FROZEN_STATE_CHANGED:'+n)
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):raise GuardStop('ORIGINAL_GRADIENT_OR_TRAINABILITY_CHANGED')
    if any(m.training for m in model.modules()):raise GuardStop('ORIGINAL_MODULE_LEFT_EVAL')


def compare(a,b,name):
    for key in ['CFP','OCT','corrected','route','prediction','fusion_for_loss']:
        exact(a[key],b[key],name+'/'+key)
    assert len(a['per_image_scores'])==len(b['per_image_scores'])
    for x,y in zip(a['per_image_scores'],b['per_image_scores']):exact(x,y,name+'/per-image')


def batch_from_cache(split,indices):
    f=torch.from_numpy(split['cfp'][indices].copy()).float().cuda()
    bags=[torch.from_numpy(split['features'][split['offsets'][i]:split['offsets'][i+1]].copy()).float().cuda() for i in indices]
    y=torch.from_numpy(split['labels'][indices].copy()).long().cuda()
    features=packed(f,bags);finite(features,'cached-features')
    return features,y


def fresh_score_check(entry,out,mask):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        slots=[]
        for slot in range(out['new_o'].shape[1]):
            x=torch.where(mask[:,slot,None],out['new_o'][:,slot],out['new_o'][:,0])
            slots.append(entry.base.second_backbones['1'].fc(x).float())
        scores=torch.stack(slots,1)
    bags=[row[m] for row,m in zip(scores,mask)]
    for a,b in zip(bags,out['per_image_scores']):exact(a,b,'fresh OCT scores from current features')
    exact(entry.median(out['OCT'],bags),out['corrected'],'fresh second-module correction')
    exact(out['prediction'],out['fusion_for_loss'],'train/inference equivalence guard')


def residual_ratios(out,original,mask):
    f,o,_=original
    rf=(out['new_f']-f).norm(dim=-1)/f.norm(dim=-1).clamp_min(1e-12)
    ro=(out['new_o'][mask]-o[mask]).norm(dim=-1)/o[mask].norm(dim=-1).clamp_min(1e-12)
    return float(rf.max()),float(ro.max())


def checkpoint(n,entry,optimizer,step,p,extra):
    target=H/n
    with target.open('xb') as f:
        torch.save(dict(cdra={k:v.detach().cpu() for k,v in entry.cdra.state_dict().items()},
            optimizer=None if optimizer is None else optimizer.optim.state_dict(),step=step,protocol_sha256=sha(H/'protocol.json'),
            base_checkpoint_sha256=p['base_checkpoint_sha256'],MSRA_sha256=p['adapter_sha256'],extra=extra),f)
    return sha(target)


def metrics_record(step,split,out):
    metrics=evaluate(out,split['labels'])['metrics']['softmax']
    with (H/f'validation_step{step:04d}.npz').open('xb') as f:
        np.savez_compressed(f,ids=split['ids'],labels=split['labels'],counts=split['counts'],logits=out)
    save(f'validation_step{step:04d}.json',dict(step=step,selection='fixed endpoint, no intermediate selection',metrics=metrics,probability_convention='softmax',average='macro'))
    return metrics


def evaluate_cached(entry,split):
    values=[]
    with torch.no_grad():
        for start in range(0,len(split['ids']),8):
            idx=list(range(start,min(start+8,len(split['ids']))))
            features,_=batch_from_cache(split,idx)
            out=entry.forward_cached(*features);finite(out,'endpoint evaluation');fresh_score_check(entry,out,features[2])
            values.append(out['prediction'].float().cpu().numpy())
    return np.concatenate(values)


def main():
    global STAGE,UPDATES,OPTIMIZERS,ENTRY
    save('started.json',dict(pid=os.getpid(),unix=time.time(),stage=STAGE,training_updates=0))
    p=read(H/'protocol.json');payload=read(H/'payload_SHA256.json')
    for n,s in payload.items():assert sha(mark(H/n))==s,n
    expected=read(H/'source_pins.json')
    for path,s in expected.items():assert sha(mark(ROOT/path))==s,path
    busy=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    assert not busy.stdout.strip(),'GPU occupied; no auto retry'
    assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.cuda.mem_get_info()[0]>=9*1024**3
    os.chdir(ROOT);torch.set_num_threads(4)
    from reproduce import seed_all
    seed_all(0)
    cfg=read(ROOT/p['sources']['configuration']);q=read(ROOT/p['sources']['resume']);tp=dict(cfg['training_params']);tp['num_workers']=0
    assert {k:tp[k] for k in p['optimizer']}==p['optimizer']
    assert tp['batch_size']==8 and tp['img_size']==448 and tp['n_class']==4
    assert q['base_checkpoint_sha256']==p['base_checkpoint_sha256']
    assert sha(mark(q['base_checkpoint']))==p['base_checkpoint_sha256']
    assert sha(mark(q['current_adapter_reference']['path']))==p['adapter_sha256']
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    STAGE='cache_provenance'
    feature_hashes=read(ROOT/p['sources']['feature_input_hashes']);provenance=read(ROOT/p['sources']['feature_provenance'])
    assert provenance['model_state_sha256']==p['full_model_state_sha256']
    assert provenance['adapter_sha256']==p['adapter_sha256'] and provenance['base_checkpoint_sha256']==p['base_checkpoint_sha256']
    assert provenance['class_order']==p['class_order']
    assert sha(ROOT/p['sources']['train_OCT'])==p['train_OCT_sha256']
    datasets={};baselines={}
    for split in ['train','val']:
        ocpath=ROOT/p['sources'][split+'_OCT'];assert feature_hashes[str(ocpath)]==sha(ocpath)
        oc=arr(ocpath);pair=arr(ROOT/p['sources'][split+'_CFP']);ref=arr(ROOT/p['sources'][split+'_baseline'])
        assert np.array_equal(oc['ids'],pair['ids']) and np.array_equal(oc['labels'],pair['labels'])
        assert np.array_equal(oc['ids'],ref['ids']) and np.array_equal(oc['labels'],ref['labels'])
        assert np.array_equal(oc['offsets'],ref['offsets']) and np.array_equal(oc['candidate_counts'],ref['counts'])
        assert np.array_equal(np.diff(oc['offsets']),oc['candidate_counts'])
        assert pair['cfp'].shape==(len(oc['ids']),768) and oc['features'].shape==(int(oc['offsets'][-1]),768)
        assert len(set(oc['ids']))==len(oc['ids']) and np.isfinite(oc['features']).all() and np.isfinite(pair['cfp']).all()
        datasets[split]=dict(oc,cfp=pair['cfp'],counts=oc['candidate_counts']);baselines[split]=ref
    assert len(datasets['train']['ids'])==610 and len(datasets['val']['ids'])==79
    assert not set(datasets['train']['ids'])&set(datasets['val']['ids'])
    mapping=read(cfg['paths']['mapping_path']);assert [mapping[c] for c in p['class_order']]==[0,1,2,3]
    annotation=mark(ROOT/'datasplit/mmc-amd_train_balance/anno.txt')
    pairs=[line.split('\t') for line in annotation.read_text().splitlines() if line]
    unique={rid:mapping[label] for rid,label in pairs}
    assert list(unique)==datasets['train']['ids'].tolist() and list(unique.values())==datasets['train']['labels'].tolist()
    assert len(pairs)==1168
    for cls in range(4):assert sum(mapping[label]==cls for _,label in pairs)==292
    lookup={str(rid):i for i,rid in enumerate(datasets['train']['ids'])}
    balanced=torch.tensor([lookup[rid] for rid,label in pairs],dtype=torch.long)
    save('cache_provenance.json',dict(train_records=610,val_records=79,train_rows=1168,train_OCT_images=len(datasets['train']['features']),
         class_order=p['class_order'],source_model_state=p['full_model_state_sha256'],base_checkpoint=p['base_checkpoint_sha256'],
         MSRA=p['adapter_sha256'],TRAIN_in_sample_not_OOF=True,patient_independence='UNKNOWN',cache_preprocessing='fixed deterministic eval preprocessing',source_hashes_verified=True))
    STAGE='load_original_frozen_model'
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    from data import build_dataloader
    from torch.utils.data import DataLoader,Subset
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
    assert bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
    original_hash=state(model.state_dict().items());assert original_hash==p['full_model_state_sha256']
    frozen_reference={n:v.detach().clone() for n,v in model.state_dict().items()}
    entry=CDRAEntry(model).eval();ENTRY=entry
    initial_cdra=state(entry.cdra.state_dict().items())
    weights=arr(ROOT/p['sources']['readout_weights'])
    for module,prefix in [(model.second_backbones['0'].fc,'cfp'),(model.second_backbones['1'].fc,'oct'),(model.route,'route')]:
        exact(module.weight,torch.from_numpy(weights[prefix+'_W']).cuda(),'current original head weight')
        exact(module.bias,torch.from_numpy(weights[prefix+'_b']).cuda(),'current original head bias')
    isolated=FrozenReadout(weights,CenteredMedianEvidence()).cuda().eval()
    STAGE='formal_entry_gate'
    chosen=[int(i) for c in range(4) for i in np.flatnonzero(datasets['train']['labels']==c)[:2]]
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
    loader.dataset.lst=list(dict(loader.dataset.lst).items())
    assert [rid for rid,label in loader.dataset.lst]==datasets['train']['ids'].tolist()
    batch=DataLoader(Subset(loader.dataset,chosen),batch_size=8,shuffle=False,num_workers=0)
    ids,xs,y=next(iter(batch));assert list(ids)==datasets['train']['ids'][chosen].tolist()
    xs={k:v.float().contiguous().cuda() for k,v in xs.items()};paths=[sorted(rid.split(',')[1].split()) for rid in ids]
    cached,labels=batch_from_cache(datasets['train'],chosen)
    captured,views,prompts=entry.capture(xs,paths,loader.dataset)
    for a,b in zip(cached,captured):exact(a,b,'formal raw capture matches current cache')
    assert_frozen(model,frozen_reference)
    with torch.no_grad():
        direct=entry.forward_cached(*cached)
        independent=isolated(*cached,native_bf16=True)
        live=entry(xs,paths,loader.dataset)
    compare(direct,independent,'production cached vs isolated zero init')
    compare(direct,live,'production full original forward vs cached zero init')
    exact(direct['prediction'],torch.from_numpy(baselines['train']['baseline_logits'][chosen]).cuda(),'current historical train endpoint')
    for j,i in enumerate(chosen):
        lo,hi=map(int,baselines['train']['offsets'][i:i+2]);exact(direct['per_image_scores'][j],torch.from_numpy(baselines['train']['native_per_view_OCT_logits'][lo:hi]).cuda(),'historical per-image scores')
    # Label-free FEATURE intervention: no adapter parameter is changed.
    ftest=cached[0].clone();otest=cached[1].clone();ftest[:,0]+=0.25
    for j,m in enumerate(cached[2]):otest[j,int(m.sum())-1,1]+=0.25
    with torch.no_grad():
        altered=entry.direct_readout(ftest,otest,cached[2])
        altered_isolated=isolated(ftest,otest,cached[2],native_bf16=True)
        altered_live=entry.readout_through_original_forward(xs,views,paths,ftest,otest,cached[2])
    compare(altered,altered_live,'new features through actual original head+median+router')
    compare(altered,altered_isolated,'new feature readout vs isolated')
    assert any(not torch.equal(a,b) for a,b in zip(altered['per_image_scores'],direct['per_image_scores']))
    # No-update autograd check through the same actual original forward.
    f,o=entry.adapt(*cached)
    live_grad=entry.readout_through_original_forward(xs,views,paths,f,o,cached[2])
    loss=F.cross_entropy(live_grad['fusion_for_loss'],labels);finite(loss,'formal gradient loss')
    grads=torch.autograd.grad(loss,list(entry.cdra.parameters()),allow_unused=False)
    assert all(torch.isfinite(g).all() for g in grads)
    names=[n for n,_ in entry.cdra.named_parameters()]
    group_norms={}
    for group,prefix in [('CFP','cfp_residual.'),('OCT','oct_residual.'),('shared','shared.')]:
        group_norms[group]=float(torch.cat([g.flatten().float() for n,g in zip(names,grads) if n.startswith(prefix)]).norm())
    assert group_norms['CFP']>0 and group_norms['OCT']>0 and group_norms['shared']==0
    assert all(v.grad is None for v in entry.cdra.parameters())
    assert state(entry.cdra.state_dict().items())==initial_cdra
    assert_frozen(model,frozen_reference)
    save('formal_entry_gate.json',dict(state='PASSED_BEFORE_OPTIMIZER_CREATION',record_ids=list(ids),candidate_counts=list(map(len,paths)),
         raw_capture_matches_current_TRAIN_CLS=True,public_image_entry_matches_isolated_and_cached=True,
         zero_init_current_baseline_and_all_per_image_scores_exact=True,label_free_new_feature_intervention_matches_all_paths=True,
         actual_EIFusion_forward_used=True,original_INT_MSRA_and_heads_preserved=True,original_second_module_preserved=True,
         max_forward_abs_difference=0,gradient_norms=group_norms,shared_zero_expected=True,original_state_unchanged=True,
         no_parameter_updates=True,optimizer_instances=0))
    del live_grad,loss,grads,live,independent,altered_live,altered_isolated,altered,f,o
    torch.cuda.empty_cache()
    STAGE='endpoint0'
    entry.eval();torch.cuda.reset_peak_memory_stats()
    before_logits=evaluate_cached(entry,datasets['val'])
    assert np.array_equal(before_logits,baselines['val']['baseline_logits']),'Endpoint0 baseline not exact'
    baseline_metrics=metrics_record(0,datasets['val'],before_logits)
    checkpoint('cdra_step0000.pt',entry,None,0,p,dict(initialization='zero residual'))
    STAGE='single_fusion_only_training'
    from nets.optimizer import Optimizer
    optim_params={**p['optimizer'],'inter_val':p['optimizer_inter_val']}
    optim_params['schedule_params']=dict(p['optimizer']['schedule_params'])
    optimizer=Optimizer([entry.cdra],optim_params);OPTIMIZERS=1
    assert {id(v) for group in optimizer.optim.param_groups for v in group['params']}=={id(v) for v in entry.cdra.parameters()}
    assert not {id(v) for group in optimizer.optim.param_groups for v in group['params']}&{id(v) for v in model.parameters()}
    save('training_started.json',dict(pid=os.getpid(),unix=time.time(),max_updates=147,optimizer=p['optimizer'],
         loss='fusion CE only',auxiliary_losses=False,route_loss=False,optimizer_instances=1,initial_lr=optimizer.get_lr(),formal_gate=sha(H/'formal_entry_gate.json')))
    entry.train();generator=torch.Generator().manual_seed(0);order=torch.randperm(len(balanced),generator=generator);pos=0
    zeros={k:0 for k in ['CFP','OCT','shared']};route_streak=0;collapse_streak=[0,0];actual_positive_lr_steps=0
    monitor_features,monitor_labels=batch_from_cache(datasets['train'],chosen)
    with torch.no_grad():monitor0=entry.forward_cached(*monitor_features)['route'].detach().clone()
    losses=[]
    for step in range(1,p['updates']+1):
        if pos+8>len(order):order=torch.randperm(len(balanced),generator=generator);pos=0
        selected=balanced[order[pos:pos+8]].tolist();pos+=8
        features,labels=batch_from_cache(datasets['train'],selected)
        assert_frozen(model,frozen_reference)
        optimizer.z_grad();out=entry.forward_cached(*features);finite(out,'training output')
        fresh_score_check(entry,out,features[2])
        loss=F.cross_entropy(out['fusion_for_loss'],labels);finite(loss,'fusion CE')
        loss.backward()
        for n,param in entry.cdra.named_parameters():
            if param.grad is None:raise GuardStop('MISSING_CDRA_GRADIENT:'+n)
            finite(param.grad,'gradient/'+n)
        unlocked=bool(torch.count_nonzero(entry.cdra.cfp_residual.weight) or torch.count_nonzero(entry.cdra.oct_residual.weight))
        norms={}
        for group,prefix in [('CFP','cfp_residual.'),('OCT','oct_residual.'),('shared','shared.')]:
            norms[group]=float(torch.cat([v.grad.flatten().float() for n,v in entry.cdra.named_parameters() if n.startswith(prefix)]).norm())
            expected_zero=(group=='shared' and not unlocked) or optimizer.get_lr()==0
            zeros[group]=zeros[group]+1 if norms[group]==0 and not expected_zero else 0
            if zeros[group]>=p['stop_conditions']['zero_gradient_streak']:raise GuardStop('LONG_ZERO_GRADIENT:'+group)
        lr=optimizer.get_lr();optimizer.g_step();UPDATES=step
        actual_positive_lr_steps+=int(lr>0)
        finite(dict(entry.cdra.named_parameters()),'CDRA parameter')
        for n,values in enumerate(optimizer.optim.state.values()):finite(values,'optimizer state/'+str(n))
        assert_frozen(model,frozen_reference)
        with torch.no_grad():
            post=entry.forward_cached(*features);finite(post,'post-update readout');fresh_score_check(entry,post,features[2])
            rf,ro=residual_ratios(post,features,features[2])
            if max(rf,ro)>p['stop_conditions']['residual_max_relative_L2']:raise GuardStop('RESIDUAL_RATIO_EXCEEDED')
        optimizer.update_lr()
        row=dict(step=step,loss=float(loss.detach()),lr=lr,positive_lr_steps=actual_positive_lr_steps,
                 gradient_norms=norms,zero_gradient_streaks=dict(zeros),CFP_max_residual_ratio=rf,OCT_max_residual_ratio=ro,
                 train_inference_equal=True,new_OCT_scores_and_second_module_consistent=True,original_state_equal=True,
                 train_record_indices=selected,unix=time.time())
        with (H/'training_log.jsonl').open('a',encoding='utf-8') as file:file.write(json.dumps(row,allow_nan=False)+'\n')
        losses.append(float(loss.detach()))
        if step%10==0 or step==147:
            with torch.no_grad():mon=entry.forward_cached(*monitor_features)
            delta=float((mon['route']-monitor0).abs().sum(1).max())
            route_streak=route_streak+1 if delta>p['stop_conditions']['route_max_L1_change'] else 0
            collapse=[]
            for k in range(2):
                increase=float((mon['route'][:,k]>0.99).float().mean()-(monitor0[:,k]>0.99).float().mean())
                collapse_streak[k]=collapse_streak[k]+1 if increase>=0.5 else 0;collapse.append(increase)
            if route_streak>=3 or max(collapse_streak)>=3:raise GuardStop('NEW_ROUTER_COLLAPSE_OR_DRIFT')
            finite(mon,'fixed train monitor')
            save(f'status_step{step:04d}.json',dict(row,monitor_max_route_L1_change=delta,new_collapse_fraction_increase=collapse,
                 monitor_seconds=time.monotonic()-START))
            print(json.dumps(dict(stage=STAGE,step=step,loss=row['loss'],seconds=time.monotonic()-START)),flush=True)
    entry.eval();STAGE='endpoint147_and_live_regression'
    endpoint_logits=evaluate_cached(entry,datasets['val']);endpoint_metrics=metrics_record(147,datasets['val'],endpoint_logits)
    # Final image-based public entry must reproduce the actual trained cached path.
    with torch.no_grad():
        trained_direct=entry.forward_cached(*cached)
        trained_live=entry(xs,paths,loader.dataset)
    compare(trained_direct,trained_live,'trained production image entry vs cached path')
    fresh_score_check(entry,trained_direct,cached[2])
    assert_frozen(model,frozen_reference)
    for v in entry.cdra.parameters():v.grad=None
    final_hash=state(model.state_dict().items());assert final_hash==original_hash
    for path,digest in READS.items():assert sha(path)==digest,'Input changed:'+path
    selected_sha=checkpoint('cdra_step0147.pt',entry,optimizer,147,p,dict(loss='fusion CE only',endpoint='fixed147'))
    predictions0=before_logits.argmax(1);predictions1=endpoint_logits.argmax(1);labels0=datasets['val']['labels']
    gained=int(((predictions0!=labels0)&(predictions1==labels0)).sum());lost=int(((predictions0==labels0)&(predictions1!=labels0)).sum())
    correct0=int((predictions0==labels0).sum());correct1=int((predictions1==labels0).sum())
    accepted=correct1>correct0 and all(endpoint_metrics[k]>=baseline_metrics[k] for k in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(endpoint_metrics['recall'],baseline_metrics['recall']))
    save('post_training_live_gate.json',dict(actual_public_image_entry_matches_trained_cached=True,new_per_image_scores_exact=True,
         corrected_scores_exact=True,route_exact=True,final_logits_exact=True,max_abs=0,original_state_equal=True))
    save('frozen_state_check.json',dict(before=original_hash,after=final_hash,every_step_exact_tensor_comparison=True,
         original_parameters_and_buffers_unchanged=True,original_gradients_None=True,only_CDRA_updated=state(entry.cdra.state_dict().items())!=initial_cdra,
         CDRA_gradients_cleared=True))
    save('input_SHA256.json',READS)
    save('completed.json',dict(state='completed',pid=os.getpid(),unix=time.time(),updates=147,positive_lr_steps=actual_positive_lr_steps,
         seed=0,CDRA_parameters=149024,loss='fusion CE only',auxiliary_losses=False,optimizer_instances=1,
         formal_entry_gate=True,post_training_live_gate=True,original_state_unchanged=True,source_inputs_unchanged=True,
         endpoint_checkpoint='cdra_step0147.pt',endpoint_checkpoint_sha256=selected_sha,baseline_metrics=baseline_metrics,endpoint_metrics=endpoint_metrics,
         baseline_correct=correct0,endpoint_correct=correct1,corrected=gained,new_errors=lost,accepted_development_candidate=accepted,
         elapsed_seconds=time.monotonic()-START,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
         no_Test=True,no_extra_seed=True,no_extension=True,stop=True))
    print('COMPLETED_SINGLE_CDRA_FUSION_ONLY',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        if ENTRY is not None:
            with (H/f'paused_cdra_step{UPDATES:04d}.pt').open('xb') as f:
                torch.save(dict(cdra={k:v.detach().cpu() for k,v in ENTRY.cdra.state_dict().items()},completed_updates=UPDATES,not_a_candidate=True),f)
        save('failed.json',dict(state='paused_for_review' if isinstance(e,GuardStop) else 'failed',stage=STAGE,
             type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),completed_updates=UPDATES,
             optimizer_instances=OPTIMIZERS,automatic_retry=False,automatic_resume=False))
        raise
