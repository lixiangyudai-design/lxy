"""One prospectively locked upstream chain. No old task-weight reuse or Test."""
from pathlib import Path
import os, sys, json, time, hashlib, random, csv, argparse, traceback, copy, subprocess
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('EI_USE_SDPA','1')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(x):print(json.dumps(x,ensure_ascii=True,allow_nan=False),flush=True)
def rows(p):
    result=[]
    for line in Path(p).read_text(encoding='utf-8-sig').splitlines():
        sep='\t' if '\t' in line else '\\t'
        result.append(line.rsplit(sep,1))
    return result
def verify_sources():
    p=read(HERE/'protocol_locked.json')
    for rel,h in p['code_SHA256'].items():assert sha(ROOT/rel)==h,('Code changed',rel)
    for rel,h in p['payload_SHA256'].items():assert sha(HERE/rel)==h,('Payload changed',rel)
    assert sha(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')==p['foundation_SHA256']
    runtime=read(HERE/'runtime_verified.json')
    assert runtime['protocol_SHA256']==sha(HERE/'protocol_locked.json')
    for rel,h in runtime['execution_code_SHA256'].items():assert sha(HERE/rel)==h,rel
    return p,runtime
def seed(seed):
    import numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
def state_hash(model,predicate=lambda n:True):
    import torch
    h=hashlib.sha256()
    for name,v in sorted(model.state_dict().items()):
        if not predicate(name):continue
        t=v.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def checkpoint(stage):return HERE/'checkpoints'/stage/'runs_0/best_model.pkl'
def config(stage,runtime):
    c=read(HERE/'configs'/f'{"EI" if stage=="MSRA" else stage}.json')
    c['paths']['image_root']=runtime['image_root']
    c['training_params']['inter_val']=118
    return c

def resource():
    import torch,shutil
    # Verify the actual training interpreter and serialized POSIX paths before launch.
    import cv2,numpy,timm,sklearn
    from data import build_dataloader
    from nets import build_model
    p=read(HERE/'protocol_locked.json')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert shutil.disk_usage(HERE).free>read(HERE/'capacity_gate.json')['required_free_bytes'],'Measured checkpoint+reserve capacity unavailable'
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
    assert not apps,('GPU occupied',apps)
    for rel,h in p['code_SHA256'].items():assert sha(ROOT/rel)==h,rel
    for rel,h in p['payload_SHA256'].items():assert sha(HERE/rel)==h,rel
    assert sha(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')==p['foundation_SHA256']
    settings=read(ROOT/'reproduction/settings.json');img=Path(settings['image_root'])
    assert (img/'cfp-448x448').is_dir() and (img/'oct').is_dir()
    for stage in ['CFP','OCT','EI']:
        cfg=read(HERE/'configs'/f'{stage}.json')
        assert cfg['paths']['collection_root']==str(HERE/'collections'),cfg['paths']
        assert cfg['paths']['mapping_path']==str(HERE/'mapping.json')
        assert cfg['training_params']['dinov2_b_ckpt']==str(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')
        if stage=='EI':
            assert cfg['training_params']['model_params']['pretrained_configs']==[str(HERE/'configs'/f'{s}.json') for s in ['CFP','OCT']]
            assert cfg['training_params']['model_params']['pretrained_ckpts']==[str(HERE/'checkpoints'/s) for s in ['CFP','OCT']]
    cf=read(HERE/'configs/CFP.json');cf['paths']['image_root']=str(img);cf['training_params']['num_workers']=0
    metadata_loader=build_dataloader(cf['paths'],cf['training_params'],cf['augmentation_params'],'fit_balance',str(HERE/'mapping.json'),True)
    assert len(metadata_loader.dataset)==936 and len(metadata_loader)==117
    assert all(len(r)==2 for r in metadata_loader.dataset.lst)
    s=read(HERE/'split_locked.json');fit=s['fit_ids'];hold=s['holdout_ids']
    full=dict(rows(ROOT/'datasplit/mmc-amd_train/anno.txt'))
    assert len(full)==610 and set(full)==set(fit+hold) and not(set(fit)&set(hold))
    for subset,key in [('fit_unique','fit_ids'),('heldout122','holdout_ids')]:
        sub=rows(HERE/'collections'/subset/'anno.txt')
        assert [i for i,y in sub]==s[key]
        assert all(full[i]==y for i,y in sub)
    runtime=dict(status='RESOURCE_AND_SOURCES_PASS',image_root=str(img),protocol_SHA256=sha(HERE/'protocol_locked.json'),
        execution_code_SHA256={n:sha(HERE/n) for n in ['run_locked_chain.py','run_disk_bounded_chain.py','export_and_diagnose.py','capacity_gate.json']},
        gpu=torch.cuda.get_device_name(0),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        free_disk_bytes=shutil.disk_usage(HERE).free,torch=torch.__version__,python=sys.version,
        original_foundation_SHA256=p['foundation_SHA256'],old_task_weights_loaded=False,Test=False,development79=False,
        time_unix=time.time(),parameter_updates=0)
    save(HERE/'runtime_verified.json',runtime);emit(runtime)

def train_stage(stage):
    import torch,numpy as np
    from data import build_dataloader
    from nets import build_model
    p,runtime=verify_sources();assert stage in p['updates'];seed(0)
    out=HERE/'stages'/stage
    assert not out.exists(),'No retry/overwrite of a started stage'
    out.mkdir(parents=True)
    started=time.monotonic();save(out/'started.json',dict(pid=os.getpid(),time_unix=time.time(),stage=stage,cap=p['updates'][stage]))
    cfg=config(stage,runtime);tp=copy.deepcopy(cfg['training_params'])
    required=['CFP','OCT'] if stage=='EI' else ['CFP','OCT','EI'] if stage=='MSRA' else []
    provenance={}
    for prior in required:
        receipt=read(HERE/'stages'/prior/'completed.json');cp=checkpoint(prior)
        assert receipt['unique_train_ids_SHA256']==sha(HERE/'collections/fit_unique/anno.txt')
        assert receipt['checkpoint_SHA256']==sha(cp)
        provenance[prior]=dict(path=str(cp),SHA256=receipt['checkpoint_SHA256'])
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'fit_balance',str(HERE/'mapping.json'),True)
    assert len(loader.dataset)==936 and len(loader)==117
    split=read(HERE/'split_locked.json');allowed=set(split['fit_ids']);forbidden=set(split['holdout_ids'])
    assert set(i for i,y in loader.dataset.lst)==allowed
    if stage=='MSRA':
        from reproduction.smsa_patch_adapter import attach_smsa_adapters
        from nets.processor import ProcessorEI
        base=build_model(tp['net'],tp,False,'mmc',0)
        base.load_model(str(checkpoint('EI')));base.model.requires_grad_(False)
        model=attach_smsa_adapters(base.model)
        class FrozenProcessor(ProcessorEI):
            def set_mode(self,mode):
                self.model.eval();self.model.smsa_adapters.train(mode=='train')
        proc=FrozenProcessor(model,tp,True)
        assert sum(t.numel() for t in model.smsa_adapters.parameters())==198016
        assert all(t.requires_grad==n.startswith('smsa_adapters.') for n,t in model.named_parameters())
    else:
        proc=build_model(tp['net'],tp,True,'mmc',0);model=proc.model
    proc.set_device([0]);proc.set_mode('train')
    # Remove frozen parameters from optimizer groups; their math and values are untouched.
    for group in proc.opt.optim.param_groups:group['params']=[t for t in group['params'] if t.requires_grad]
    original_backward=proc._backward
    def checked_backward(loss):
        assert torch.isfinite(loss).all(),'Nonfinite loss before update'
        original_backward(loss)
        for n,t in model.named_parameters():
            if not t.requires_grad:assert t.grad is None,n
            elif t.grad is not None:assert torch.isfinite(t.grad).all(),('Nonfinite gradient before update',n)
    proc._backward=checked_backward
    trainable={n for n,t in model.named_parameters() if t.requires_grad}
    assert trainable
    frozen_names=set(model.state_dict())-trainable
    frozen_before=state_hash(model,lambda n:n in frozen_names)
    before=state_hash(model)
    assert proc.opt.lr_schedule is not None
    save(out/'initialization.json',dict(stage=stage,upstream=provenance,config=cfg,
        initialization='original external DINO only' if stage in ['CFP','OCT'] else 'new488 task weights only',
        trainable_names=sorted(trainable),trainable_count=sum(t.numel() for t in model.parameters() if t.requires_grad),
        frozen_SHA256=frozen_before,initial_state_SHA256=before,unique_train_ids_SHA256=sha(HERE/'collections/fit_unique/anno.txt'),
        holdout_ids_SHA256=sha(HERE/'collections/heldout122/anno.txt'),cap=p['updates'][stage],
        checkpoint_selection='fixed terminal; no validation calls',precision=p['precision'][stage]))
    torch.cuda.reset_peak_memory_stats();steps=0;epoch=0;seen=set();inner_nonzero=False
    use_amp=p['precision'][stage]=='bf16'
    with (out/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','epoch','loss','lr_before','gradient_norm','missing_gradient_tensors','elapsed_seconds']);writer.writeheader()
        while steps<p['updates'][stage]:
            epoch+=1
            for ids,xs,y in loader:
                assert set(ids)<=allowed and not(set(ids)&forbidden)
                seen.update(ids);lr=proc.opt.get_lr()
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=use_amp):scores,loss=proc.fit(xs,y,[0])
                steps+=1
                assert torch.isfinite(loss).all() and torch.isfinite(scores).all(),'Nonfinite training output'
                norms=[];missing=[]
                for n,t in model.named_parameters():
                    if not t.requires_grad:assert t.grad is None,n
                    elif t.grad is None:missing.append(n)
                    else:
                        assert torch.isfinite(t.grad).all(),n
                        norms.append(float(t.grad.float().norm()))
                        if stage=='MSRA' and not n.endswith('up.weight') and float(t.grad.float().norm())>0:inner_nonzero=True
                assert sum(norms)>0,'All gradients zero'
                if stage=='MSRA':
                    assert not missing,missing
                    assert all(not m.training for n,m in model.named_modules() if n and not n.startswith('smsa_adapters'))
                    if steps>=20:assert inner_nonzero,'Unexpected sustained zero inner MSRA gradient'
                writer.writerow(dict(step=steps,epoch=epoch,loss=float(loss.detach()),lr_before=lr,
                    gradient_norm=sum(v*v for v in norms)**.5,missing_gradient_tensors=len(missing),elapsed_seconds=time.monotonic()-started))
                if steps==1 or steps%118==0 or steps==p['updates'][stage]:
                    f.flush();emit(dict(stage=stage,step=steps,cap=p['updates'][stage],loss=float(loss.detach()),seconds=time.monotonic()-started))
                if steps>=p['updates'][stage]:break
    assert len(seen)==488,'Some unique fit records never seen'
    assert state_hash(model,lambda n:n in frozen_names)==frozen_before,'Frozen state mutated'
    assert state_hash(model)!=before,'No trainable state change'
    model.zero_grad(set_to_none=True);proc.set_mode('eval')
    cp=checkpoint(stage);cp.parent.mkdir(parents=True,exist_ok=False)
    proc.save_model(str(cp))
    receipt=dict(state='COMPLETE_FIXED_ENDPOINT',stage=stage,updates=steps,cap=p['updates'][stage],
        unique_seen=len(seen),unique_train_ids_SHA256=sha(HERE/'collections/fit_unique/anno.txt'),
        excluded122_seen_by_training=False,validation_seen=False,Test=False,upstream=provenance,
        checkpoint=str(cp),checkpoint_SHA256=sha(cp),checkpoint_selection='terminal only',
        frozen_parameters_and_buffers_unchanged=True,final_state_SHA256=state_hash(model),
        seconds=time.monotonic()-started,GPU=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    verify_sources();save(out/'completed.json',receipt);emit(receipt)

def chain():
    assert not (HERE/'chain_started.json').exists(),'No automatic second chain'
    save(HERE/'chain_started.json',dict(pid=os.getpid(),time_unix=time.time(),scope='ONE upstream-excluded diagnostic'))
    begin=time.monotonic()
    for stage in ['CFP','OCT','EI','MSRA']:
        subprocess.run([sys.executable,str(__file__),'--stage',stage],check=True,env=os.environ.copy())
    subprocess.run([sys.executable,str(HERE/'export_and_diagnose.py')],check=True,env=os.environ.copy())
    save(HERE/'chain_completed.json',dict(state='COMPLETE_STOPPED',seconds=time.monotonic()-begin,no_M3_fit=True,no_Test=True,no_extra_run=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['resource','chain','CFP','OCT','EI','MSRA'],required=True)
    args=parser.parse_args()
    try:
        resource() if args.stage=='resource' else chain() if args.stage=='chain' else train_stage(args.stage)
    except Exception:
        failed=HERE/f'FAILED_{args.stage}_{time.time_ns()}.json'
        save(failed,dict(state='STOP_NO_AUTO_RETRY',stage=args.stage,traceback=traceback.format_exc(),time_unix=time.time()))
        raise
