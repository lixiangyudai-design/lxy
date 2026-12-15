"""Bounded train-only prototype construction + three cached-feature head screens.

No Test, backbone fine-tuning, residual score, validation prototype update, or
automatic retries. A new frozen-feature protocol, not an original PNP reproduction
or a matched-budget EI training experiment. All author-independent code.
"""
import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import sys
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.branch_diagnostic_20261019 import read, save, sha, now, measure
from reproduction.prototype_evidence_20261021 import (cpu_unit, update_bank,
    prototype_responses, EvidenceHead, PooledPatchHead, CLASS_ORDER)

OUT = ROOT / 'reproduction/innovation_seed0_prototype_evidence_20261021'
LIMIT, INTERVAL, CLUSTER_PASSES = 1470, 147, 10
OWNED = None


def context():
    import torch
    from reproduce import seed_all
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings = read(ROOT/'reproduction/settings.json')
    cfg_path = Path(settings['configs']['fusion'])
    cfg = read(cfg_path)
    assert settings['collections'][:2] == ['mmc-amd_train_balance', 'mmc-amd_val']
    assert read(cfg['paths']['mapping_path']) == dict(zip(CLASS_ORDER, range(4)))
    assert cfg['training_params']['batch_size'] == 8
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    ref_path = OUT/'baseline_msra_reference.json'
    ref = read(ref_path)
    files = {str(p):sha(p) for p in [Path(__file__), ROOT/'reproduction/prototype_evidence_20261021.py',
        ROOT/'reproduction/settings.json', cfg_path, ref_path,
        ROOT/'nets/ei_fusion.py', ROOT/'data/dataset.py', ROOT/'data/dataloader.py',
        ROOT/'data/augmentation.py', ROOT/'reproduction/ccf_residual_20261021.py',
        ROOT/'reproduction/smsa_patch_adapter.py', ROOT/'reproduction/shared_gate_control_20261019.py',
        ROOT/'reproduction/branch_diagnostic_20261019.py']}
    files.update(read(ROOT/'reproduction/shared_gate_20261019/seed0/initialization.json')['same_seed_task_weights_and_config'])
    files[ref['checkpoint']] = ref['checkpoint_sha256']
    files[ref['validation_npz']] = ref['validation_npz_sha256']
    for p,h in files.items():
        assert sha(p) == h, p
    seed_all(0)
    return settings, cfg, ref, files


def build(cfg, ref):
    from nets import build_model
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    return load_msra_baseline(build_model(cfg['training_params']['net'],
        cfg['training_params'], False, 'mmc', 0).model, ref)


def install_capture(model):
    """Hooks read the existing final norm; no replacement of encoder forward."""
    captured = {}
    def hook(key):
        def collect(module, args, result):
            captured[key] = result.detach()
        return collect
    handles = [model.second_backbones[k].backbone.norm.register_forward_hook(hook(k)) for k in ['0','1']]
    return captured, handles


def forward_features(model, xs, captured):
    import torch
    captured.clear()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        result = model(xs)
    assert set(captured) == {'0','1'}
    patches = []
    for k in ['0','1']:
        b,i = xs[int(k)].shape[:2]
        backbone = model.second_backbones[k].backbone
        prefix = 1 + int(getattr(backbone,'num_register_tokens',0))
        feature = captured[k]
        assert feature.shape == (b*i, prefix+1024+1, 768), feature.shape
        patches.append(feature[:,prefix:prefix+1024].float().reshape(b,i,1024,768))
    # Keep image dimension; current MMC loader deliberately selects only one.
    assert all(p.shape[1] == 1 for p in patches)
    return result[0].float(), patches


def loaders(cfg):
    from data import build_dataloader
    tp = copy.deepcopy(cfg['training_params']); tp['num_workers'] = 0
    train = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],
        'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
    rows = list(train.dataset.lst)
    unique = {}
    for row in rows:
        assert row[0] not in unique or unique[row[0]] == row
        unique[row[0]] = row
    train.dataset.lst = list(unique.values())
    val = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],
        'mmc-amd_val',cfg['paths']['mapping_path'],False)
    assert len(val.dataset) == 79
    assert not set(unique) & {r[0] for r in val.dataset.lst}
    return train,val,rows


def images_manifest(train,val):
    paths = set()
    for loader in [train,val]:
        for row in loader.dataset.lst:
            for images in loader.dataset.get_img_paths(row[0]).values():
                assert len(images) == 1
                paths.update(images)
    return {str(p):sha(p) for p in sorted(paths)}


def preflight():
    global OWNED
    import torch
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest = OUT/'preflight'; dest.mkdir()
    OWNED = dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid()})
    settings,cfg,ref,files = context()
    unit = cpu_unit()
    train,val,rows = loaders(cfg)
    indices = [next(i for i,r in enumerate(train.dataset.lst) if r[1] == c) for c in CLASS_ORDER]
    examples = [train.dataset[i] for i in indices]
    xs = {m:torch.from_numpy(np.stack([r[1][m] for r in examples])).float().cuda() for m in [0,1]}
    labels = torch.tensor([r[2] for r in examples],device='cuda')
    assert labels.tolist() == [0,1,2,3]
    model = build(cfg,ref)
    base_hash = tensor_hash(model.state_dict().items())
    model.cuda().eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        plain = model(xs)[0].float()
    captured,handles = install_capture(model)
    readout,patches = forward_features(model,xs,captured)
    assert torch.equal(plain,readout), 'Read-only hooks must preserve existing model predictions'
    banks = torch.stack([torch.nn.functional.normalize(p[:,0,[0,341,682]].clone(),dim=-1) for p in patches])
    bank_initial = banks.clone()
    responses = torch.stack([prototype_responses(p,banks[m]) for m,p in enumerate(patches)],1)
    head = EvidenceHead().cuda()
    opt = torch.optim.SGD(head.parameters(),lr=.01,momentum=.95)
    losses=[]
    for step in range(32):
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(head(responses),labels)
        loss.backward()
        assert torch.isfinite(head.weights.grad).all() and head.weights.grad.abs().sum()>0
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        opt.step(); losses.append(float(loss.detach()))
    assert torch.equal(banks,bank_initial)
    torch.cuda.reset_peak_memory_stats()
    xs8={k:v.repeat(2,1,1,1,1) for k,v in xs.items()}
    score8,patch8=forward_features(model,xs8,captured)
    response8=torch.stack([prototype_responses(p,banks[m]) for m,p in enumerate(patch8)],1)
    opt.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(head(response8),labels.repeat(2)).backward()
    assert torch.isfinite(head.weights.grad).all()
    frozen_ok=tensor_hash(model.state_dict().items())==base_hash
    assert frozen_ok and all(sha(p)==h for p,h in files.items())
    save(dest/'passed.json',{'state':'passed','time':now(),'unit':unit,'base_parameter_sha256':base_hash,
        'head_parameters':24,'frozen_state_unchanged':True,'frozen_gradients_none':True,
        'hook_preserves_original_predictions':True,'patch_shapes':[list(p.shape) for p in patches],
        'bank_inference_immutable':True,'real_training_cases':4,'gradient_probe_steps':32,
        'first_CE':losses[0],'last_CE':losses[-1],'scope':'gradient and interface probe, not overfit success',
        'batch8_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'unique_training_cases':len(train.dataset),'balanced_training_rows':len(rows),
        'one_deterministic_image_per_modality':True,'no_new_residual_or_encoder_blocks':True,
        'source_input_sha256':files,'test_evaluated':False})
    print(json.dumps({'preflight_passed':True,'time':now()}),flush=True)


def extract(loader,split,model,captured,dest,ref):
    import torch
    paths=[]; ids_all=[]; labels_all=[]; scores_all=[]
    folder=OUT/'feature_cache'/split; folder.mkdir(parents=True)
    for step,(ids,xs,labels) in enumerate(loader):
        xs={k:v.float().cuda() for k,v in xs.items()}
        scores,patches=forward_features(model,xs,captured)
        path=folder/f'batch{step:04d}.pt'
        payload={'ids':list(ids),'labels':labels.cpu(),
                 'patches':torch.stack([p.cpu() for p in patches],1),
                 'baseline_scores':scores.cpu()}
        assert payload['patches'].dtype==torch.float32
        torch.save(payload,path)
        paths.append(path); ids_all.extend(ids);labels_all.extend(labels.tolist());scores_all.append(scores.cpu().numpy())
        if step%5==0 or step==len(loader)-1:
            record={'time':now(),'stage':'feature_extraction','split':split,'cases':len(ids_all),'total':len(loader.dataset)}
            save(dest/f'extract_{split}_{step:04d}.json',record)
            print(json.dumps(record),flush=True)
        del xs,scores,patches,payload
    scores=np.concatenate(scores_all)
    if split=='val':
        baseline=np.load(ref['validation_npz'],allow_pickle=False)
        assert np.array_equal(np.array(ids_all),baseline['ids'])
        assert np.array_equal(np.array(labels_all),baseline['labels'])
        assert np.array_equal(scores,baseline['scores']), 'Frozen base must exactly reproduce all 79 saved scores'
    return paths,ids_all,np.array(labels_all),scores


def load_batch(path,device='cuda'):
    import torch
    b=torch.load(path,map_location='cpu',weights_only=True)
    return b,{k:v.to(device) if hasattr(v,'to') else v for k,v in b.items()}


def cluster(paths,dest):
    import torch
    import torch.nn.functional as F
    # Train-only seed reservoir, equal fixed number of patches per unique case.
    rng=torch.Generator().manual_seed(0)
    reservoirs=[[[] for _ in range(4)] for _ in range(2)]
    for path in paths:
        b=torch.load(path,map_location='cpu',weights_only=True)
        for i,c in enumerate(b['labels'].tolist()):
            idx=torch.randperm(1024,generator=rng)[:16]
            for m in range(2):
                reservoirs[m][c].append(b['patches'][i,m,0,idx])
    banks={}
    for k in [1,3]:
        bank=torch.empty(2,4,k,768)
        for m in range(2):
            for c in range(4):
                points=F.normalize(torch.cat(reservoirs[m][c]),dim=-1)
                if k==1:
                    bank[m,c,0]=F.normalize(points.mean(0),dim=0)
                else:
                    ix=torch.randperm(len(points),generator=rng)[:k]
                    bank[m,c]=points[ix]
        banks[k]=bank.cuda()
    for epoch in range(CLUSTER_PASSES):
        for path in paths:
            b,cuda=load_batch(path)
            for k in [1,3]:
                for m in range(2):
                    update_bank(banks[k][m],cuda['patches'][:,m,0],cuda['labels'])
        save(dest/f'cluster_pass{epoch+1:02d}.json',{'time':now(),'completed_passes':epoch+1,
             'total_passes':CLUSTER_PASSES,'training_only':True})
        print(json.dumps({'stage':'prototype_clustering','pass':epoch+1,'time':now()}),flush=True)
    banks={k:v.cpu() for k,v in banks.items()}
    torch.save({'banks':banks,'seed':0,'training_only':True,'passes':CLUSTER_PASSES,
        'no_foreground_pseudo_mask':True,'class_order':CLASS_ORDER},OUT/'prototype_banks.pt')
    return banks


def responses(paths,banks):
    import torch
    import torch.nn.functional as F
    out={1:[],3:[],'pooled':[]}
    cuda_banks={k:v.cuda() for k,v in banks.items()}
    for path in paths:
        b,cuda=load_batch(path)
        p=cuda['patches']
        out['pooled'].append(F.normalize(p.float(),dim=-1).mean((2,3)).cpu())
        for k in [1,3]:
            out[k].append(torch.stack([prototype_responses(p[:,m],cuda_banks[k][m]) for m in range(2)],1).cpu())
    return {k:torch.cat(v) for k,v in out.items()}


def full_metrics(scores,labels):
    from sklearn.metrics import average_precision_score,precision_recall_fscore_support
    result=measure(scores,labels)
    p,r,f,_=precision_recall_fscore_support(labels,scores.argmax(1),labels=list(range(4)),zero_division=0)
    result.update(Precision=float(p.mean()),Recall=float(r.mean()),F1=float(f.mean()),
        class_precision=p.tolist(),class_F1=f.tolist(),
        class_AP=average_precision_score(np.eye(4)[labels],scores,average=None).tolist())
    return result


def train():
    global OWNED
    import torch
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest=OUT/'screen';dest.mkdir();OWNED=dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid(),'seed':0,'max_head_updates':LIMIT,
        'prototype_passes':CLUSTER_PASSES,'test_evaluated':False})
    settings,cfg,ref,files=context()
    pre=read(OUT/'preflight/passed.json');assert pre['state']=='passed'
    assert files==pre['source_input_sha256']
    assert read(OUT/'formal_launch_review.json')['state']=='passed'
    train_loader,val_loader,balanced_rows=loaders(cfg)
    image_hashes=images_manifest(train_loader,val_loader)
    save(dest/'image_manifest.json',image_hashes)
    model=build(cfg,ref)
    base_hash=tensor_hash(model.state_dict().items())
    assert base_hash==pre['base_parameter_sha256']
    model.cuda().eval()
    captured,handles=install_capture(model)
    save(dest/'initialization.json',{'time':now(),'base_parameter_sha256':base_hash,
         'base_checkpoint':ref['checkpoint'],'base_checkpoint_sha256':ref['checkpoint_sha256'],
         'all_original_parameters_frozen':True,'prototype_head_parameters':24,
         'no_residual_classifier':True,'no_new_encoder_blocks':True,
         'source_input_sha256':files,'unique_train_cases':len(train_loader.dataset),
         'balanced_train_rows':len(balanced_rows),'val_cases':79,'train_inference_transforms':True,
         'one_deterministic_image_per_modality':True,'original_Trainer_not_used_for_cached_head_screen':True})
    tr_paths,tr_ids,tr_y,tr_base=extract(train_loader,'train',model,captured,dest,ref)
    va_paths,va_ids,va_y,va_base=extract(val_loader,'val',model,captured,dest,ref)
    assert tensor_hash(model.state_dict().items())==base_hash
    for h in handles:h.remove()
    del captured,model
    gc.collect();torch.cuda.empty_cache()
    banks=cluster(tr_paths,dest)
    train_features=responses(tr_paths,banks)
    val_features=responses(va_paths,banks)
    torch.save({'train_features':train_features,'val_features':val_features,
         'train_ids':tr_ids,'val_ids':va_ids,'train_labels':torch.from_numpy(tr_y),
         'val_labels':torch.from_numpy(va_y)},OUT/'cached_head_features.pt')
    index={v:i for i,v in enumerate(tr_ids)}
    balanced_index=torch.tensor([index[r[0]] for r in balanced_rows])
    assert len(balanced_index)==1168
    heads={'prototype_K3':EvidenceHead(3),'prototype_K1':EvidenceHead(1),'pooled_linear':PooledPatchHead()}
    feature_keys={'prototype_K3':3,'prototype_K1':1,'pooled_linear':'pooled'}
    optimizers={k:torch.optim.SGD(h.parameters(),lr=.01,momentum=.95,weight_decay=.0001) for k,h in heads.items()}
    y=torch.from_numpy(tr_y)
    generator=torch.Generator().manual_seed(0)
    best={};records={k:[] for k in heads}
    def validate(step):
        for name,head in heads.items():
            with torch.no_grad():s=head(val_features[feature_keys[name]]).numpy()
            metrics=full_metrics(s,va_y)
            row={'iteration':step,'time':now(),'metrics':metrics}
            folder=dest/name;folder.mkdir(exist_ok=True)
            save(folder/f'validation_step{step:04d}.json',row)
            np.savez_compressed(folder/f'validation_step{step:04d}.npz',ids=np.array(va_ids),labels=va_y,scores=s)
            records[name].append(row)
            if name not in best or metrics['mAP']>best[name]['metrics']['mAP']:
                best[name]=row
                torch.save({'head_name':name,'iteration':step,'state_dict':head.state_dict(),
                    'prototype_banks':banks.get(feature_keys[name]),'base_checkpoint_sha256':ref['checkpoint_sha256'],
                    'class_order':CLASS_ORDER,'temperature':.2},OUT/f'best_{name}.pt')
            print(json.dumps({'head':name,'iteration':step,'mAP':metrics['mAP'],'mS2':metrics['mS2']}),flush=True)
    validate(0)
    permutation=balanced_index[torch.randperm(len(balanced_index),generator=generator)]
    cursor=0
    with (dest/'head_training.jsonl').open('x') as log:
        for step in range(1,LIMIT+1):
            if cursor>=len(permutation):
                permutation=balanced_index[torch.randperm(len(balanced_index),generator=generator)];cursor=0
            ix=permutation[cursor:cursor+8];cursor+=8
            lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/(LIMIT-147)))
            losses={}
            for name,head in heads.items():
                opt=optimizers[name];opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(head(train_features[feature_keys[name]][ix]),y[ix])
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
                opt.step();losses[name]=float(loss.detach())
            log.write(json.dumps({'iteration':step,'lr':lr,'CE':losses})+'\n')
            if step%INTERVAL==0:
                log.flush();validate(step)
    assert abs(lr-1e-6)<1e-12
    assert all(sha(p)==h for p,h in files.items())
    assert all(sha(p)==h for p,h in image_hashes.items())
    frozen=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    assert tensor_hash(frozen.items())==base_hash
    baseline=full_metrics(va_base,va_y)
    completed={'state':'completed','time':now(),'seed':0,'head_updates':LIMIT,
       'prototype_passes':CLUSTER_PASSES,'frozen_state_unchanged':True,'source_inputs_unchanged':True,
       'images_unchanged':True,'all_79_baseline_outputs_exact':True,'base_parameter_sha256':base_hash,
       'baseline':baseline,'results':{},'test_evaluated':False,'server_remains_on':True,
       'protocol':'frozen deterministic feature screen; not matched original end-to-end training',
       'prototype_banks_sha256':sha(OUT/'prototype_banks.pt')}
    for name,head in heads.items():
        torch.save({'state_dict':head.state_dict(),'iteration':LIMIT},OUT/f'final_{name}.pt')
        checkpoint=OUT/f'best_{name}.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        check=type(head)() if name!='prototype_K1' else EvidenceHead(1)
        check.load_state_dict(state['state_dict'],strict=True)
        with torch.no_grad():s=check(val_features[feature_keys[name]]).numpy()
        assert np.array_equal(s,np.load(dest/name/f"validation_step{best[name]['iteration']:04d}.npz")['scores'])
        assert best[name]==max(records[name],key=lambda r:r['metrics']['mAP'])
        result={'best_by_raw_mAP':best[name],'final':records[name][-1],
          'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
          'parameters':sum(p.numel() for p in head.parameters()),
          'difference_pp':{k:100*(best[name]['metrics'][k]-baseline[k]) for k in ['mAP','mAUC','mS2','accuracy']}}
        result['accepted']=bool(best[name]['metrics']['mAP']>baseline['mAP']+1e-10 and best[name]['metrics']['mS2']>=baseline['mS2']-1e-10)
        completed['results'][name]=result
    save(dest/'completed.json',completed)
    os.sync()
    print(json.dumps(completed),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','train'])
    args=parser.parse_args()
    try:
        globals()[args.phase]()
    except Exception as exc:
        if OWNED is not None:
            save(OWNED/'failed.json',{'time':now(),'pid':os.getpid(),'error':str(exc),'traceback':traceback.format_exc()})
        raise
