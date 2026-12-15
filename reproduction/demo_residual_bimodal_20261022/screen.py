"""Residual DeMo development screen on immutable EI+MSRA token caches."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT))
from reproduction.branch_diagnostic_20261019 import read,save,sha,now
from reproduction.shared_gate_control_20261019 import tensor_hash
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from residual_demo import ResidualDeMo,FrozenEIReadout
OWNED=None

def state(model): return {n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
def gpu_jobs():
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return [int(x.strip()) for x in s.splitlines() if x.strip()]

def context():
    from reproduce import seed_all
    torch.set_num_threads(4);seed_all(0)
    assert not [p for p in gpu_jobs() if p!=os.getpid()],'Other GPU task exists'
    assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_bf16_supported()
    cfg=read(OUT/'protocol.json');old=ROOT/cfg['cache_source']
    ref=read(ROOT/cfg['baseline_reference'])
    assert sha(ref['checkpoint'])==cfg['baseline_checkpoint_sha256']==ref['checkpoint_sha256']
    assert sha(ROOT/cfg['initial_demo'])==cfg['initial_demo_sha256']
    assert sha(ROOT/cfg['metrics_source'])==cfg['metrics_sha256']
    assert list(CLASS_NAMES)==cfg['class_order']
    assert read(old/'prepare/passed.json')['state']=='passed'
    assert read(old/'server_post_verification.json')['state']=='passed'
    sources=read(old/'prepare/source_manifest.json')
    sources.update(read(old/'prepare/image_manifest.json'))
    sources.update(read(old/'prepare/cache_manifest.json'))
    # Include the reviewed shared metric function and all new executable/config sources.
    for p in [OUT/'screen.py',OUT/'residual_demo.py',OUT/'run_phase.py',OUT/'protocol.json',ROOT/cfg['metrics_source']]:
        sources[str(p)]=sha(p)
    assert all(sha(p)==h for p,h in sources.items()),'Source/cache/image drift'
    meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True)
    assert len(meta['train']['ids'])==610 and len(meta['val']['ids'])==79
    assert not set(meta['train']['ids'])&set(meta['val']['ids'])
    assert torch.bincount(meta['train']['labels'][meta['balanced_index']],minlength=4).tolist()==[292]*4
    mm={s:np.load(old/f'cache/{s}_tokens.npy',mmap_mode='r',allow_pickle=False) for s in ['train','val']}
    return cfg,old,ref,sources,meta,mm

def fresh(cfg):
    head=ResidualDeMo(cfg['alpha'])
    initial=torch.load(ROOT/cfg['initial_demo'],map_location='cpu',weights_only=True)
    assert initial['trained'] is False
    head.demo.load_state_dict(initial['state_dict'],strict=True)
    assert sum(p.numel() for p in head.parameters())==183232
    assert sum(p.numel() for p in head.parameters() if p.requires_grad)==183040
    return head

def batch(mm,indices):
    # Copy from mmap outside inference_mode: ordinary tensors are safe for backward.
    return torch.from_numpy(np.array(mm[indices],copy=True)).cuda()

def validation(head,mm,base_logits,labels):
    head.eval();before=tensor_hash(head.state_dict().items())
    final=[];delta=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(labels),8):
            x=batch(mm,slice(i,i+8));b=torch.from_numpy(base_logits[i:i+8].copy()).cuda()
            out=head(x,b);final.append(out['final_logits'].cpu().numpy());delta.append(out['delta_logits'].float().cpu().numpy())
    assert tensor_hash(head.state_dict().items())==before,'Validation mutated head parameters or BN buffers'
    final=np.concatenate(final);delta=np.concatenate(delta)
    y=torch.from_numpy(labels).long()
    ce=float(torch.nn.functional.cross_entropy(torch.from_numpy(final),y))
    m=evaluate(final,labels)['metrics']['softmax']
    head.train()
    return final,delta,m,ce

def prepare():
    global OWNED
    dest=OUT/'prepare';dest.mkdir();OWNED=dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid(),'phase':'prepare'})
    cfg,old,ref,sources,meta,mm=context();save(dest/'source_manifest.json',sources)
    # Load the original full checkpoint on CPU only, without attaching any module.
    full=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    assert sum(t.numel() for n,t in full.items() if n.startswith('smsa_adapters.'))==198016
    assert len([n for n in full if n.startswith('smsa_adapters.')])==28
    readout=FrozenEIReadout(full).cuda().eval()
    readout_hash=tensor_hash(readout.state_dict().items())
    assert all(not p.requires_grad for p in readout.parameters())
    del full
    (OUT/'cache').mkdir();cached={}
    expected=np.load(old/'prepare/baseline_validation.npz',allow_pickle=False)
    for split in ['val','train']:
        rows=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(mm[split]),8):
                rows.append(readout(batch(mm[split],slice(i,i+8))).float().cpu().numpy())
        logits=np.concatenate(rows);assert logits.shape==(len(meta[split]['ids']),4)
        if split=='val':
            assert np.array_equal(logits,expected['scores']),'Cached-CLS readout does not exactly reproduce original EI+MSRA scores'
            assert np.array_equal(np.array(meta[split]['ids']),expected['ids'])
            assert np.array_equal(meta[split]['labels'].numpy(),expected['labels'])
        file=OUT/f'cache/{split}_ei_logits.npy';np.save(file,logits);cached[str(file)]=sha(file)
        np.savez_compressed(dest/f'baseline_{split}.npz',ids=np.array(meta[split]['ids']),labels=meta[split]['labels'].numpy(),scores=logits)
    save(dest/'logit_cache_manifest.json',cached)
    torch.save({'state_dict':state(readout),'base_checkpoint_sha256':ref['checkpoint_sha256']},dest/'frozen_readout.pt')
    head=fresh(cfg)
    torch.save({'state_dict':state(head),'trained':False,'class_order':cfg['class_order'],'alpha':cfg['alpha']},OUT/'initial_residual.pt')
    init_hash=tensor_hash(head.state_dict().items())
    save(dest/'initialization.json',{'state_sha256':init_hash,'file_sha256':sha(OUT/'initial_residual.pt'),
        'demo_initial_source_sha256':cfg['initial_demo_sha256'],'alpha':cfg['alpha'],
        'parameters':183232,'trainable':183040,'classifier_weight_std':float(head.demo.classifier.weight.detach().std()),
        'classifier_not_zero':bool(torch.count_nonzero(head.demo.classifier.weight)),
        'frozen_readout_state_sha256':readout_hash,'MSRA_parameters_in_base':198016})
    head.cuda().train()
    labels=meta['train']['labels'].tolist()
    indices=[i for c in range(4) for i in [j for j,y in enumerate(labels) if y==c][:2]]
    x=batch(mm['train'],indices);y=meta['train']['labels'][indices].cuda()
    b=torch.from_numpy(np.load(OUT/'cache/train_ei_logits.npy')[indices].copy()).cuda().requires_grad_(True)
    x.requires_grad_(True);input_hash=tensor_hash([('tokens',x),('base_logits',b)])
    opt=torch.optim.SGD([p for p in head.parameters() if p.requires_grad],lr=.01,momentum=.9,weight_decay=.0001)
    assert {id(p) for p in head.parameters() if p.requires_grad}=={id(p) for g in opt.param_groups for p in g['params']}
    gradients=[];losses=[];first_max=None
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=head(x,b)
            assert result['delta_logits'].shape==result['ei_logits'].shape==result['final_logits'].shape==(8,4)
            assert torch.equal(result['final_logits'],b.detach().float()+head.alpha*result['delta_logits'].float())
            loss=torch.nn.functional.cross_entropy(result['final_logits'],y)
        if step==0:
            first_max=float((head.alpha*result['delta_logits'].float()).abs().max().detach())
            assert first_max<=cfg['initial_max_abs_correction_gate']
        loss.backward()
        grad={n:float(p.grad.norm()) if p.grad is not None else None for n,p in head.named_parameters() if p.requires_grad}
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in head.parameters() if p.requires_grad)
        assert x.grad is None and b.grad is None
        assert all(p.grad is None for p in readout.parameters())
        opt.step();gradients.append(grad);losses.append(float(loss.detach()))
    assert tensor_hash([('tokens',x),('base_logits',b)])==input_hash
    assert tensor_hash(readout.state_dict().items())==readout_hash
    assert tensor_hash(head.state_dict().items())!=init_hash
    final,delta,_,_=validation(head,mm['val'],np.load(OUT/'cache/val_ei_logits.npy'),meta['val']['labels'].numpy())
    # Smoke updates are discarded; a pristine head is separately evaluated for scale only.
    pristine=fresh(cfg).cuda()
    init_final,init_delta,_,_=validation(pristine,mm['val'],np.load(OUT/'cache/val_ei_logits.npy'),meta['val']['labels'].numpy())
    max_val=float(np.abs(cfg['alpha']*init_delta).max())
    assert max_val<=cfg['initial_max_abs_correction_gate']
    baseline=evaluate(expected['scores'],expected['labels'])['metrics']['softmax']
    independent=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
    assert np.array_equal(independent['ids'],expected['ids']) and np.array_equal(independent['labels'],expected['labels'])
    controls={'A_EI_MSRA':baseline,'B_independent_DeMo441':evaluate(independent['scores'],expected['labels'])['metrics']['softmax']}
    save(OUT/'controls.json',controls)
    assert all(sha(p)==h for p,h in sources.items())
    save(dest/'passed.json',{'state':'passed','time':now(),'baseline79_exact':True,
        'frozen_readout_unchanged':True,'original_full_checkpoint_unchanged':True,'source_inputs_unchanged':True,
        'all39_initial_gradients_nonzero_finite':True,'gradient_norms':gradients,'smoke_CE':losses,
        'smoke_steps':2,'smoke_training_state_discarded':True,'full_batch_size':8,
        'initial_max_abs_correction_train':first_max,'initial_max_abs_correction_val':max_val,
        'initial_val_argmax_changes':int((init_final.argmax(1)!=expected['scores'].argmax(1)).sum()),
        'validation_parameters_BN_unchanged':True,'base_and_feature_gradients_None':True,
        'cache_normal_tensor_backward_passed':True,'no_Test':True,'formal_training_started':False})
    os.sync()

def run():
    global OWNED
    dest=OUT/'run';dest.mkdir();OWNED=dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid(),'phase':'run','seed':0})
    cfg,old,ref,sources,meta,mm=context()
    assert read(OUT/'prepare/passed.json')['state']=='passed'
    assert read(OUT/'formal_launch_review.json')['state']=='passed'
    assert sources==read(OUT/'prepare/source_manifest.json')
    caches=read(OUT/'prepare/logit_cache_manifest.json');assert all(sha(p)==h for p,h in caches.items())
    train_logits=np.load(OUT/'cache/train_ei_logits.npy');val_logits=np.load(OUT/'cache/val_ei_logits.npy')
    head=fresh(cfg);init=torch.load(OUT/'initial_residual.pt',map_location='cpu',weights_only=True)
    assert not init['trained'] and sha(OUT/'initial_residual.pt')==read(OUT/'prepare/initialization.json')['file_sha256']
    head.load_state_dict(init['state_dict'],strict=True);head.cuda().train()
    opt=torch.optim.SGD([p for p in head.parameters() if p.requires_grad],**{k:v for k,v in cfg['optimizer'].items() if k!='name'})
    assert {id(p) for p in head.parameters() if p.requires_grad}=={id(p) for g in opt.param_groups for p in g['params']}
    best=None;rows=[]
    def validate(step):
        nonlocal best
        with torch.random.fork_rng(devices=[0]):
            scores,delta,m,ce=validation(head,mm['val'],val_logits,meta['val']['labels'].numpy())
        row={'time':now(),'iteration':step,'metrics':m,'validation_CE':ce,
             'head_state_sha256':tensor_hash(head.state_dict().items()),'alpha':cfg['alpha']}
        if best is None or m['mAP']>best['metrics']['mAP']:
            best=dict(row)
            torch.save({'state_dict':state(head),'iteration':step,'alpha':cfg['alpha'],
                'class_order':cfg['class_order'],'base_checkpoint_sha256':ref['checkpoint_sha256']},dest/'best_head.pt')
        row['best_iteration']=best['iteration'];row['best_mAP']=best['metrics']['mAP']
        save(dest/f'validation_step{step:04d}.json',row)
        np.savez_compressed(dest/f'validation_step{step:04d}.npz',ids=np.array(meta['val']['ids']),
            labels=meta['val']['labels'].numpy(),scores=scores,ei_logits=val_logits,delta_logits=delta)
        rows.append(row);print(json.dumps({'stage':'validation','step':step,'mAP':m['mAP'],'mS2':m['mS2'],'CE':ce,'best':best['iteration']}),flush=True)
    validate(0)
    generator=torch.Generator().manual_seed(0);balanced=meta['balanced_index']
    perm=balanced[torch.randperm(len(balanced),generator=generator)];cursor=0
    with (dest/'training.jsonl').open('x',encoding='utf8') as log:
        for step in range(1,cfg['updates']+1):
            if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=generator)];cursor=0
            ix=perm[cursor:cursor+8];cursor+=8;assert len(ix)==8
            x=batch(mm['train'],ix.numpy());b=torch.from_numpy(train_logits[ix.numpy()].copy()).cuda();y=meta['train']['labels'][ix].cuda()
            lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/1323))
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=head(x,b);loss=torch.nn.functional.cross_entropy(result['final_logits'],y)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
            opt.step()
            row={'time':now(),'iteration':step,'CE':float(loss.detach()),'lr':lr,'alpha':cfg['alpha'],
                'indices':ix.tolist(),'labels':y.cpu().tolist(),'best_iteration':best['iteration'],
                'ordered_row_sha256':hashlib.sha256(''.join(meta['train']['row_sha256'][i] for i in ix.tolist()).encode()).hexdigest()}
            if step==1 or step%147==0:row['actual_input_sha256']=tensor_hash([('tokens',x),('ei_logits',b)])
            log.write(json.dumps(row)+'\n')
            if step%20==0:
                log.flush();save(dest/f'status_step{step:04d}.json',row)
            if step%147==0:log.flush();validate(step)
    torch.save({'state_dict':state(head),'iteration':1470,'alpha':cfg['alpha'],
        'class_order':cfg['class_order'],'base_checkpoint_sha256':ref['checkpoint_sha256']},dest/'final_head.pt')
    selected=max(rows,key=lambda r:r['metrics']['mAP']);assert selected['iteration']==best['iteration']
    payload=torch.load(dest/'best_head.pt',map_location='cpu',weights_only=True)
    assert tensor_hash(payload['state_dict'].items())==best['head_state_sha256']
    baseline=read(OUT/'controls.json')['A_EI_MSRA'];m=best['metrics'];tol=1e-10
    accepted=bool(m['mAP']>baseline['mAP']+tol and m['mS2']>=baseline['mS2']-tol and all(m['recall'][i]>=baseline['recall'][i]-tol for i in [1,2]))
    assert all(sha(p)==h for p,h in sources.items()) and all(sha(p)==h for p,h in caches.items())
    completed={'state':'completed','time':now(),'seed':0,'iterations':1470,'alpha':cfg['alpha'],
        'selection':'max unrounded softmax validation mAP; earliest exact tie','best':best,'final':rows[-1],
        'accepted':accepted,'acceptance_rule':cfg['acceptance'],'base_and_historical_files_unchanged':True,
        'source_cache_images_unchanged':True,'only_demo_optimized':True,'server_kept_on':True,'no_Test':True,
        'best_checkpoint_sha256':sha(dest/'best_head.pt'),'final_checkpoint_sha256':sha(dest/'final_head.pt')}
    save(dest/'completed.json',completed);save(OUT/'summary.json',completed);os.sync()
    print(json.dumps({'state':'completed','accepted':accepted,'best':best['iteration']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','run']);a=p.parse_args()
    try:prepare() if a.phase=='prepare' else run()
    except Exception as exc:
        if OWNED is not None:
            save(OWNED/'failed.json',{'state':'failed','time':now(),'error':str(exc),'traceback':traceback.format_exc(),'no_automatic_retry':True});os.sync()
        raise
