"""Paired NLL-strength mechanism control; one trunk, two serial router updates.

Separate experiment namespace; never overwrites reference code/config/checkpoints.
No test collection, test labels, early stopping or automatic restart/shutdown.
"""
import argparse
import copy
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
OUT=ROOT/'reproduction/shared_gate_20261019'
ARMS={'nll_010':.1,'nll_005':.05}
STEPS=1470
INTERVAL=147
SOURCES=['nets/processor.py','nets/ei_fusion.py','nets/models.py','nets/optimizer.py',
         'data/dataset.py','data/dataloader.py','reproduction/diagnose_s2_20261019.py',
         'reproduction/shared_gate_control_20261019.py']

def now():return datetime.now().astimezone().isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def write(p,obj,replace=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and not replace:raise RuntimeError('Refuse overwrite '+str(p))
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
def emit(obj):print(json.dumps(obj),flush=True)
def tensor_hash(items):
    import torch
    h=hashlib.sha256()
    for n,t in sorted(items):
        x=t.detach().cpu().contiguous()
        h.update(n.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def unit():
    import torch
    import torch.nn.functional as F
    from nets.processor import route_supervision_loss
    torch.set_num_threads(1);torch.manual_seed(17)
    feature=torch.randn(4,6,requires_grad=True)
    branch=torch.randn(4,2,4,requires_grad=True)
    y=torch.tensor([0,1,2,3]);a=torch.nn.Linear(6,2);b=copy.deepcopy(a)
    prior=torch.tensor([1.,.001]);target=(torch.stack([F.cross_entropy(branch[:,i],y,reduction='none') for i in range(2)],1)*prior).argmin(1)
    def loss(head,weight):
        p=head(feature.detach()).softmax(1)
        score=(branch.detach()*p[:,:,None]).sum(1)
        return F.cross_entropy(score,y)+weight*route_supervision_loss(p,target)
    la=loss(a,.1);lb=loss(b,.1)
    ga=torch.autograd.grad(la,tuple(a.parameters()),retain_graph=True)
    gb=torch.autograd.grad(lb,tuple(b.parameters()),retain_graph=True)
    assert all(torch.equal(x,z) for x,z in zip(ga,gb))
    assert all(x is None for x in torch.autograd.grad(lb,(feature,branch),allow_unused=True))
    delta0={n:p.detach().clone() for n,p in a.named_parameters()}
    with torch.no_grad():
        for p in a.parameters():p.add_(.25)
    target_state=copy.deepcopy(a.state_dict());a.load_state_dict(delta0);a.load_state_dict(target_state)
    assert all(torch.equal(v,a.state_dict()[k]) for k,v in target_state.items())
    return {'passed':True,'equal_weight_router_gradients_equal':True,'detached_feature_and_branch_gradients_none':True,'state_delta_roundtrip':True}

def setup(seed,workers=8):
    import torch
    from reproduce import seed_all
    from data import build_dataloader
    from nets import build_model
    from nets.optimizer import Optimizer
    if os.environ.get('EI_USE_SDPA')!='1':raise RuntimeError('EI_USE_SDPA=1 required')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    settings=read(ROOT/'reproduction/settings.json');cfg_path=Path(settings['configs']['fusion'])
    cfg=read(cfg_path);tp=copy.deepcopy(cfg['training_params'])
    assert tp['route_sup']=='ce' and tp.get('route_loss_impl','nll')=='nll'
    assert tp['prior_gaps']==[1,.001] and tp['route_sup_loss_weight']==.1
    assert tp['mm_loss_weight']==1 and tp['first_single_loss_weight']==.3 and tp['second_single_loss_weight']==1
    assert tp['batch_size']==8 and tp['lr_schedule']=='CosineWithWarmup'
    assert cfg['augmentation_params'][0]['size_h']==cfg['augmentation_params'][1]['size_h']==448
    tp['inter_val']=INTERVAL;tp['num_workers']=workers
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint'];torch.set_num_threads(4);seed_all(seed)
    train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],settings['collections'][0],cfg['paths']['mapping_path'],True)
    val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],settings['collections'][1],cfg['paths']['mapping_path'],False)
    assert len(train.dataset)==1168 and len(val.dataset)==79
    processor=build_model(tp['net'],tp,True,'mmc',seed)
    model=processor.model.to('cuda:0');b=copy.deepcopy(model.route)
    assert {id(p) for g in processor.opt.optim.param_groups for p in g['params']}=={id(p) for p in model.parameters()}
    b_opt=Optimizer([b],copy.deepcopy(tp))
    assert tensor_hash(model.route.named_parameters())==tensor_hash(b.named_parameters())
    assert not ({id(p) for p in model.parameters()}&{id(p) for p in b.parameters()})
    captured={}
    def capture(module,args):
        assert len(args)==1 and args[0].ndim==2 and args[0].shape[1]==1536
        assert not args[0].requires_grad
        captured['features']=args[0].detach()
    hook=model.route.register_forward_pre_hook(capture)
    files={str(cfg_path):sha(cfg_path),settings['base_checkpoint']:sha(settings['base_checkpoint'])}
    for p in tp['model_params']['pretrained_configs']:
        files[str(p)]=sha(p)
    for collection in [settings['collections'][0],settings['collections'][1]]:
        p=Path(cfg['paths']['collection_root'])/collection/'anno.txt';files[str(p)]=sha(p)
    p=Path(cfg['paths']['mapping_path']);files[str(p)]=sha(p)
    for folder in tp['model_params']['pretrained_ckpts']:
        p=Path(folder)/f'runs_{seed}/best_model.pkl';files[str(p)]=sha(p)
    return settings,cfg,tp,processor,model,b,b_opt,train,val,captured,hook,files

def forward(model,b,xs,captured):
    import torch
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a_score,first,second,a_route=model(xs)
        features=captured.pop('features')
        b_route=b(features).softmax(1)
        stacked=torch.stack([second[i] for i in [0,1]],dim=1).detach()
        b_score=(stacked*b_route[:,:,None]).sum(1)
    assert a_score.shape==b_score.shape==(next(iter(xs.values())).shape[0],4)
    assert a_route.shape==b_route.shape==(a_score.shape[0],2)
    return {'nll_010':a_score.float(),'nll_005':b_score.float()},first,second,{'nll_010':a_route.float(),'nll_005':b_route.float()}

def losses(scores,first,second,routes,y):
    import torch
    import torch.nn.functional as F
    from nets.processor import route_supervision_loss
    target=(torch.stack([F.cross_entropy(second[k].float().detach(),y,reduction='none') for k in [0,1]],1)*torch.tensor([1.,.001],device=y.device)).argmin(1)
    branch_loss=sum(.3*F.cross_entropy(first[k].float(),y)+F.cross_entropy(second[k].float(),y) for k in [0,1])
    head_losses={k:F.cross_entropy(scores[k],y)+weight*route_supervision_loss(routes[k],target) for k,weight in ARMS.items()}
    return branch_loss,head_losses,target

def preflight():
    import torch
    import torch.nn.functional as F
    from data import build_dataloader
    dest=OUT/'preflight'
    if dest.exists():raise RuntimeError('Preflight already exists; inspect before any retry')
    dest.mkdir(parents=True);write(dest/'started.json',{'time':now(),'pid':os.getpid()})
    values=setup(0,0)
    settings,cfg,tp,processor,model,b,b_opt,train,val,captured,hook,files=values
    # One real image pair per class, deterministic/no augmentation; never test data.
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train',cfg['paths']['mapping_path'],False)
    picks=[]
    for cls in range(4):picks.append(next(i for i,row in enumerate(loader.dataset.lst) if row[1]==['no_amd','dry_amd','pcv','wet_amd'][cls]))
    rows=[loader.dataset[i] for i in picks]
    xs={k:torch.tensor(__import__('numpy').stack([r[1][k] for r in rows]),device='cuda:0',dtype=torch.float32) for k in [0,1]}
    y=torch.tensor([r[2] for r in rows],device='cuda:0');assert y.tolist()==[0,1,2,3]
    model.eval();b.eval();scores,first,second,routes=forward(model,b,xs,captured)
    assert torch.equal(scores['nll_010'],scores['nll_005']) and torch.equal(routes['nll_010'],routes['nll_005'])
    branch_loss,head_losses,target=losses(scores,first,second,routes,y)
    from nets.processor import route_supervision_loss
    equal_b=F.cross_entropy(scores['nll_005'],y)+.1*route_supervision_loss(routes['nll_005'],target)
    ga=torch.autograd.grad(head_losses['nll_010'],tuple(model.route.parameters()),retain_graph=True)
    gb=torch.autograd.grad(equal_b,tuple(b.parameters()),retain_graph=True)
    assert all(torch.equal(a,z) for a,z in zip(ga,gb)), 'Equal-weight heads differ'
    branch_params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('route.')]
    leakage=torch.autograd.grad(head_losses['nll_005'],branch_params,allow_unused=True,retain_graph=True)
    assert all(g is None for g in leakage)
    sample=model.second_backbones['0'].fc.weight
    pure=torch.autograd.grad(branch_loss,sample,retain_graph=True)[0]
    combined=torch.autograd.grad(branch_loss+sum(head_losses.values()),sample)[0]
    assert torch.equal(pure,combined) and pure.norm()>0
    # The classifier-only grad probe stops before the encoders. Release its
    # retained graph before a new image forward, rather than holding two graphs.
    del scores,first,second,routes,branch_loss,head_losses,target,equal_b,ga,gb,leakage,pure,combined
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    # Tiny-batch overfit: disable augmentation/dropout/weight decay/warmup.
    main_opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.001,momentum=.95,weight_decay=0)
    other_opt=torch.optim.SGD(b.parameters(),lr=.001,momentum=.95,weight_decay=0)
    trace=[]
    for step in range(1,201):
        main_opt.zero_grad(set_to_none=True);other_opt.zero_grad(set_to_none=True)
        scores,first,second,routes=forward(model,b,xs,captured)
        branch_loss,heads,target=losses(scores,first,second,routes,y)
        (branch_loss+heads['nll_010']).backward();heads['nll_005'].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(model.route.parameters())+list(b.parameters()))
        main_opt.step();other_opt.step()
        if step==1 or step%20==0:
            record={'step':step,'classification':{k:{'CE':float(F.cross_entropy(v,y).detach()),'accuracy':float((v.argmax(1)==y).float().mean())} for k,v in scores.items()}}
            trace.append(record);emit({'phase':'preflight_overfit',**record})
    with torch.inference_mode():scores,_,_,_=forward(model,b,xs,captured)
    final={k:{'CE':float(F.cross_entropy(v,y)),'accuracy':float((v.argmax(1)==y).float().mean())} for k,v in scores.items()}
    assert all(v['accuracy']==1 and v['CE']<.05 for v in final.values()),'4-pair overfit failed; formal run prohibited'
    assert all(sha(p)==h for p,h in files.items())
    result={'state':'passed','time':now(),'unit':unit(),'input_shapes':{str(k):list(v.shape) for k,v in xs.items()},
            'same_weight_scores_and_gradients_equal':True,'alternative_head_branch_gradients_none':True,
            'combined_branch_gradient_equals_branch_loss_only':True,'tiny_batch_200_steps':trace,'final':final,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
            'source_input_hashes':files,'source_sha256':{n:sha(ROOT/n) for n in SOURCES},'no_test_data':True,'formal_initialization_unmodified':True}
    write(dest/'passed.json',result);hook.remove();emit({'phase':'PREFLIGHT_PASSED','final':final})

def checkpoint(model,b,arm,path,base_ref,step,branch_sha):
    import torch
    params={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    if arm=='nll_005':
        for n,p in b.named_parameters():params['route.'+n]=p.detach().cpu().clone()
    obj={'format':'trainable_parameter_delta_v1','base_initial_checkpoint':base_ref,'step':step,'arm':arm,
         'branch_trainable_sha256':branch_sha,'state_dict':params}
    tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp);tmp.replace(path)
    return {'path':str(path),'sha256':sha(path),'step':step,'branch_trainable_sha256':branch_sha}

def train_seed(seed):
    import torch
    import numpy as np
    from reproduction.diagnose_s2_20261019 import metrics
    dest=OUT/f'seed{seed}'
    if dest.exists():raise RuntimeError('Partial/completed seed exists; no automatic retry')
    if shutil.disk_usage(OUT).free<6*1024**3:raise RuntimeError('Less than 6 GiB free; do not delete original results')
    dest.mkdir();write(dest/'started.json',{'time':now(),'seed':seed,'pid':os.getpid()})
    start=time.monotonic()
    settings,cfg,tp,processor,model,b,b_opt,train,val,captured,hook,files=setup(seed)
    initial=dest/'initial_state.pt'
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},initial)
    base_ref={'path':str(initial),'sha256':sha(initial)}
    frozen=lambda:tensor_hash([(n,p) for n,p in model.named_parameters() if not p.requires_grad]+list(model.named_buffers()))
    frozen_sha=frozen();initial_route_sha=tensor_hash(model.route.named_parameters())
    write(dest/'initialization.json',{'base':base_ref,'initial_route_sha256':initial_route_sha,'frozen_parameters_and_buffers_sha256':frozen_sha,
        'same_seed_task_weights_and_config':files,'train_rows':len(train.dataset),'validation_cases':len(val.dataset),
        'inter_val':INTERVAL,'steps':STEPS,'source_sha256':{n:sha(ROOT/n) for n in SOURCES}})
    best={k:{'mAP':-1.} for k in ARMS};validation=[];step=0
    def validate(step):
        model.eval();b.eval();ys=[];ids=[];all_scores={k:[] for k in ARMS};all_routes={k:[] for k in ARMS}
        with torch.inference_mode():
            for names,xs,y in val:
                xs={k:v.float().to('cuda:0') for k,v in xs.items()}
                scores,_,_,routes=forward(model,b,xs,captured)
                ids.extend(names);ys.append(y.numpy())
                for k in ARMS:all_scores[k].append(scores[k].cpu().numpy());all_routes[k].append(routes[k].cpu().numpy())
        y=np.concatenate(ys);assert len(y)==len(set(ids))==79
        branch_sha=tensor_hash((n,p) for n,p in model.named_parameters() if p.requires_grad and not n.startswith('route.'))
        record={'step':step,'time':now(),'branch_trainable_sha256':branch_sha,'arms':{}}
        arrays={'ids':np.array(ids),'labels':y}
        for k in ARMS:
            score=np.concatenate(all_scores[k]);route=np.concatenate(all_routes[k]);m=metrics(score,y)
            assert np.isfinite(score).all() and np.isfinite(route).all()
            m['mean_oct_gate']=float(route[:,1].mean());record['arms'][k]=m
            arrays[k+'_scores']=score;arrays[k+'_routes']=route
            if m['mAP']>best[k]['mAP']:
                cp=checkpoint(model,b,k,dest/f'{k}_best_delta.pt',base_ref,step,branch_sha)
                best[k]={'mAP':m['mAP'],'step':step,'metrics':m,'checkpoint':cp}
        np.savez_compressed(dest/f'validation_step{step:04d}.npz',**arrays)
        write(dest/f'validation_step{step:04d}.json',record);validation.append(record)
        write(OUT/'status.json',{'state':'running','seed':seed,'step':step,'total_steps':STEPS,'time':now(),
             'pid':os.getpid(),'elapsed_seed_seconds':time.monotonic()-start,'latest_validation':record},True)
        emit({'phase':'validation','seed':seed,**record})
        model.train();b.train()
    validate(0)
    log=(dest/'training.jsonl').open('x',encoding='utf-8',buffering=1)
    while step<STEPS:
        for names,xs,y in train:
            if step>=STEPS:break
            tick=time.monotonic();processor.opt.z_grad();b_opt.z_grad()
            xs={k:v.float().to('cuda:0') for k,v in xs.items()};y=y.long().to('cuda:0')
            lr=processor.opt.get_lr();assert lr==b_opt.get_lr()
            scores,first,second,routes=forward(model,b,xs,captured)
            branch_loss,heads,target=losses(scores,first,second,routes,y)
            total=branch_loss+heads['nll_010'];assert torch.isfinite(total) and torch.isfinite(heads['nll_005'])
            total.backward();heads['nll_005'].backward()
            for p in list(model.route.parameters())+list(b.parameters()):
                assert p.grad is not None and torch.isfinite(p.grad).all()
            processor.opt.g_step();b_opt.g_step();processor.opt.update_lr();b_opt.update_lr();step+=1
            row={'step':step,'lr_used':lr,'branch_loss':float(branch_loss.detach()),'head_losses':{k:float(v.detach()) for k,v in heads.items()},
                 'oct_prior_target_fraction':float((target==1).float().mean()),'seconds':time.monotonic()-tick,
                 'batch_names_sha256':hashlib.sha256('\n'.join(names).encode()).hexdigest()}
            log.write(json.dumps(row)+'\n')
            if step%20==0:write(OUT/'status.json',{'state':'running','seed':seed,'step':step,'total_steps':STEPS,'time':now(),'pid':os.getpid(),'elapsed_seed_seconds':time.monotonic()-start,'training':row},True)
            if step%INTERVAL==0:validate(step)
    log.close();assert step==STEPS and frozen()==frozen_sha
    assert all(sha(p)==h for p,h in files.items()) and sha(initial)==base_ref['sha256']
    branch_sha=validation[-1]['branch_trainable_sha256']
    finals={k:checkpoint(model,b,k,dest/f'{k}_final_delta.pt',base_ref,step,branch_sha) for k in ARMS}
    # Reconstruct each delta against the frozen initial state on CPU and verify
    # the full resulting state hash against the in-memory trained endpoint.
    reconstructed={}
    expected_state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    for arm in ARMS:
        base=torch.load(initial,map_location='cpu');delta=torch.load(finals[arm]['path'],map_location='cpu')['state_dict']
        assert set(delta)=={n for n,p in model.named_parameters() if p.requires_grad}
        base.update(delta);expected=dict(expected_state)
        if arm=='nll_005':expected.update({'route.'+n:p.detach().cpu() for n,p in b.named_parameters()})
        assert tensor_hash(base.items())==tensor_hash(expected.items())
        reconstructed[arm]=True;del base,delta,expected;gc.collect()
    completion={'state':'completed','seed':seed,'finished_at':now(),'steps':step,'elapsed_seconds':time.monotonic()-start,
                'final_validation':validation[-1],'best_validation_mAP':best,'final_checkpoints':finals,
                'delta_reconstruction_verified':reconstructed,'frozen_state_unchanged':True,'input_files_unchanged':True,
                'test_evaluated':False,'branch_shared_physically_each_forward':True}
    write(dest/'completed.json',completion);hook.remove();emit({'phase':'seed_completed','seed':seed,'elapsed_seconds':completion['elapsed_seconds']})
    del model,b,processor,b_opt,train,val,expected_state;gc.collect();torch.cuda.empty_cache()

def run():
    if not (OUT/'preflight/passed.json').exists():raise RuntimeError('Successful real-batch preflight required')
    passed=read(OUT/'preflight/passed.json')
    assert all(sha(ROOT/n)==h for n,h in passed['source_sha256'].items()),'Code changed after preflight'
    assert all(sha(p)==h for p,h in passed['source_input_hashes'].items()),'Inputs changed after preflight'
    if (OUT/'run_started.json').exists():raise RuntimeError('Run already started; no automatic resume/retry')
    manifest={'started_at':now(),'pid':os.getpid(),'seeds':[0,1,2],'arms':ARMS,'steps_per_seed':STEPS,'validation_interval':INTERVAL,
        'same_step_endpoint_primary':True,'separate_best_mAP_secondary':True,'test_evaluated':False,'source_sha256':{n:sha(ROOT/n) for n in SOURCES},
        'scope':'Mechanism experiment with shared evolving branches and identical initial routers; not an exact replay of the original Accelerate data-order trajectory',
        'precision':'BF16 autocast forward, FP32 loss and SGD params; SDPA',
        'initialization':'Original same-seed CFP/OCT task checkpoints; do not load selected fusion checkpoints',
        'execution':'Seeds and router updates serial; no subagents, retries or shutdown'}
    write(OUT/'run_started.json',manifest)
    for seed in [0,1,2]:train_seed(seed)
    assert all(sha(ROOT/n)==h for n,h in manifest['source_sha256'].items())
    completed=[read(OUT/f'seed{s}/completed.json') for s in [0,1,2]]
    write(OUT/'summary.json',{'state':'completed','finished_at':now(),'protocol':manifest,'seeds':completed,'test_evaluated':False})
    write(OUT/'status.json',{'state':'completed','time':now(),'pid':os.getpid(),'seeds_completed':3},True)
    emit({'phase':'SHARED_GATE_CONTROL_COMPLETE','time':now()})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['unit','preflight','run']);mode=parser.parse_args().mode
    try:
        if mode=='unit':emit(unit())
        elif mode=='preflight':preflight()
        else:run()
    except Exception:
        if mode!='unit':write(OUT/f'{mode}_failed.json',{'time':now(),'pid':os.getpid(),'traceback':traceback.format_exc()},True)
        raise
