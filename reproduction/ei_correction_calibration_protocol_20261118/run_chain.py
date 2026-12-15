"""One new390-only original-EI chain; fixed endpoints; no new module or Test."""
from pathlib import Path
import os,sys,time,json,hashlib,random,copy,subprocess,argparse,traceback,csv
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,obj):
    path=HERE/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(obj):print(json.dumps(obj,ensure_ascii=True),flush=True)
def rows(p):return [line.rsplit('\t',1) for line in Path(p).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
def seed():
    import torch,numpy as np
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
def state_hash(model,predicate=lambda n:True):
    import torch
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):
        if not predicate(n):continue
        t=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def checkpoint(stage):return HERE/'checkpoints'/stage/'runs_0/best_model.pkl'
def verify_sources(require_runtime=True):
    lock=read(HERE/'execution_lock.json');p=read(HERE/'protocol_locked.json')
    assert sha(HERE/'protocol_locked.json')==lock['base_protocol_SHA256']
    for rel,h in lock['source_SHA256'].items():assert sha(ROOT/rel)==h,rel
    for rel,h in lock['payload_SHA256'].items():assert sha(HERE/rel)==h,rel
    assert sha(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')==p['foundation_SHA256']
    runtime=read(HERE/'runtime_verified.json') if require_runtime else None
    if runtime:assert runtime['execution_lock_SHA256']==sha(HERE/'execution_lock.json')
    return p,lock,runtime
def config(stage,runtime):
    cfg=read(HERE/'configs'/f'{stage}.json');cfg['paths']['image_root']=runtime['image_root']
    assert cfg['training_params']['inter_val']==94
    return cfg

def resource():
    import torch,shutil
    from data import build_dataloader
    p,lock,_=verify_sources(False)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip();assert not apps,('GPU occupied',apps)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ck=HERE/'checkpoints';assert ck.is_symlink() and str(ck.resolve())==lock['checkpoint_storage']
    assert shutil.disk_usage(ck).free>lock['required_checkpoint_free_bytes']
    assert shutil.disk_usage(HERE).free>128*1024**2,'Task metadata/export reserve unavailable'
    s=read(HERE/'split_execution.json');up=set(s['upstream_ids']);cal=set(s['calibration_ids']);dev=set(s['development_ids']);quarantine=set(s['quarantine_ids'])
    assert [len(x) for x in [up,cal,dev,quarantine]]==[390,97,122,1]
    assert not any(a&b for i,a in enumerate([up,cal,dev,quarantine]) for b in [up,cal,dev,quarantine][i+1:])
    paths={}
    for subset,key in [('upstream_unique','upstream_ids'),('calibration97','calibration_ids'),('development122','development_ids'),('quarantine1','quarantine_ids')]:
        data=rows(HERE/'collections'/subset/'anno.txt');assert [r for r,y in data]==s[key]
        paths[subset]={v for r,y in data for part in r.split(',') for v in part.split()}
    assert not any(paths[a]&paths[b] for i,a in enumerate(paths) for b in list(paths)[i+1:])
    for group in read(HERE/'known_duplicates.json'):
        if group['type']!='EXACT_FILE_BYTES':continue
        active=[role for role in ['upstream_unique','calibration97','development122'] if set(group['paths'])&paths[role]]
        assert len(active)<=1,('Known byte-identical images cross active roles',group['paths'],active)
    settings=read(ROOT/'reproduction/settings.json');image_root=Path(settings['image_root'])
    cf=read(HERE/'configs/CFP.json');cf['paths']['image_root']=str(image_root);cf['training_params']['num_workers']=0
    loader=build_dataloader(cf['paths'],cf['training_params'],cf['augmentation_params'],'upstream_balance',str(HERE/'mapping.json'),True)
    assert len(loader.dataset)==748 and len(loader)==94 and set(r for r,y in loader.dataset.lst)==up
    for stage in ['CFP','OCT','EI']:
        c=read(HERE/'configs'/f'{stage}.json');assert c['paths']['collection_root']==str(HERE/'collections')
        assert c['paths']['output_root']==str(HERE/'checkpoints') and c['paths']['mapping_path']==str(HERE/'mapping.json')
        assert c['training_params']['custom_pretrained'] is None
        assert c['training_params']['dinov2_b_ckpt']==str(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')
        if stage=='EI':
            assert c['training_params']['model_params']['pretrained_ckpts']==[str(HERE/'checkpoints'/s) for s in ['CFP','OCT']]
            assert c['training_params']['model_params']['pretrained_configs']==[str(HERE/'configs'/f'{s}.json') for s in ['CFP','OCT']]
    runtime=dict(status='RESOURCE_AND_ROLES_PASS',execution_lock_SHA256=sha(HERE/'execution_lock.json'),image_root=str(image_root),GPU=torch.cuda.get_device_name(0),
        GPU_total_bytes=torch.cuda.get_device_properties(0).total_memory,checkpoint_storage=str(ck.resolve()),checkpoint_free_bytes=shutil.disk_usage(ck).free,
        task_partition_free_bytes=shutil.disk_usage(HERE).free,upstream=390,calibration=97,development=122,quarantine=1,Test=False,updates=0,torch=torch.__version__)
    save('runtime_verified.json',runtime);emit(runtime)

def train(stage):
    import torch
    from data import build_dataloader
    from nets import build_model
    p,lock,runtime=verify_sources();assert stage in ['CFP','OCT','EI'];seed()
    out=HERE/'stages'/stage;assert not out.exists(),'Started stage must not be retried automatically';out.mkdir(parents=True)
    started=time.monotonic();save(f'stages/{stage}/started.json',dict(pid=os.getpid(),time_unix=time.time(),stage=stage,cap=p['updates'][stage]))
    cfg=config(stage,runtime);tp=copy.deepcopy(cfg['training_params']);provenance={}
    if stage=='EI':
        for other in ['CFP','OCT']:
            receipt=read(HERE/'stages'/other/'completed.json');cp=checkpoint(other)
            assert receipt['unique_train_ids_SHA256']==sha(HERE/'collections/upstream_unique/anno.txt') and receipt['unique_seen']==390
            assert sha(cp)==receipt['checkpoint_SHA256'];provenance[other]=dict(checkpoint=str(cp),SHA256=sha(cp))
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'upstream_balance',str(HERE/'mapping.json'),True)
    split=read(HERE/'split_execution.json');allowed=set(split['upstream_ids']);forbidden=set(split['calibration_ids']+split['development_ids']+split['quarantine_ids'])
    assert len(loader.dataset)==748 and len(loader)==94 and set(r for r,y in loader.dataset.lst)==allowed
    proc=build_model(tp['net'],tp,True,'mmc',0);model=proc.model
    assert not hasattr(model,'smsa_adapters')
    assert not any('smsa' in n.lower() or 'msra' in n.lower() for n,_ in model.named_parameters())
    proc.set_device([0]);proc.set_mode('train')
    for group in proc.opt.optim.param_groups:group['params']=[q for q in group['params'] if q.requires_grad]
    old_backward=proc._backward
    def checked_backward(loss):
        assert torch.isfinite(loss).all(),'Nonfinite loss before update';old_backward(loss)
        for n,q in model.named_parameters():
            if not q.requires_grad:assert q.grad is None,n
            elif q.grad is not None:assert torch.isfinite(q.grad).all(),n
    proc._backward=checked_backward
    trainable={n for n,q in model.named_parameters() if q.requires_grad};frozen=set(model.state_dict())-trainable
    frozen_before=state_hash(model,lambda n:n in frozen);initial=state_hash(model)
    save(f'stages/{stage}/initialization.json',dict(stage=stage,config=cfg,upstream=provenance,initial_state_SHA256=initial,
        trainable_names=sorted(trainable),trainable_count=sum(q.numel() for q in model.parameters() if q.requires_grad),frozen_SHA256=frozen_before,
        initialization='external DINO only' if stage!='EI' else 'new390 task weights only',MSRA=False,checkpoint_selection='fixed terminal only'))
    steps=0;epoch=0;seen=set();torch.cuda.reset_peak_memory_stats()
    with (out/'training_loss.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','epoch','loss','lr_before','gradient_norm','missing_gradient_tensors','elapsed_seconds']);writer.writeheader()
        while steps<p['updates'][stage]:
            epoch+=1
            for ids,xs,y in loader:
                assert set(ids)<=allowed and not set(ids)&forbidden
                seen.update(ids);lr=proc.opt.get_lr()
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=p['precision'][stage]=='CUDA_BF16'):
                    scores,loss=proc.fit(xs,y,[0])
                steps+=1;assert torch.isfinite(loss).all() and torch.isfinite(scores).all()
                norms=[];missing=[]
                for n,q in model.named_parameters():
                    if not q.requires_grad:assert q.grad is None,n
                    elif q.grad is None:missing.append(n)
                    else:
                        assert torch.isfinite(q.grad).all() and torch.isfinite(q).all(),n
                        norms.append(float(q.grad.float().norm()))
                assert sum(norms)>0,'All trainable gradients zero'
                writer.writerow(dict(step=steps,epoch=epoch,loss=float(loss.detach()),lr_before=lr,gradient_norm=sum(v*v for v in norms)**.5,
                    missing_gradient_tensors=len(missing),elapsed_seconds=time.monotonic()-started))
                if steps==1 or steps%94==0 or steps==p['updates'][stage]:
                    f.flush();emit(dict(stage=stage,step=steps,cap=p['updates'][stage],loss=float(loss.detach()),seconds=time.monotonic()-started))
                if steps>=p['updates'][stage]:break
    assert len(seen)==390 and state_hash(model,lambda n:n in frozen)==frozen_before
    assert state_hash(model)!=initial
    model.zero_grad(set_to_none=True);proc.set_mode('eval')
    cp=checkpoint(stage);cp.parent.mkdir(parents=True,exist_ok=False);proc.save_model(str(cp))
    verify_sources()
    receipt=dict(state='COMPLETE_FIXED_ENDPOINT',stage=stage,updates=steps,unique_seen=len(seen),upstream=provenance,MSRA=False,
        unique_train_ids_SHA256=sha(HERE/'collections/upstream_unique/anno.txt'),calibration_seen=False,development_seen=False,quarantine_seen=False,Test=False,
        checkpoint=str(cp),checkpoint_SHA256=sha(cp),final_state_SHA256=state_hash(model),frozen_parameters_and_buffers_unchanged=True,
        seconds=time.monotonic()-started,GPU=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save(f'stages/{stage}/completed.json',receipt);emit(receipt)

def chain():
    assert not (HERE/'chain_started.json').exists(),'No automatic second chain'
    save('chain_started.json',dict(pid=os.getpid(),time_unix=time.time(),stage_order=['CFP','OCT','EI','calibration97_export']))
    start=time.monotonic()
    for stage in ['CFP','OCT','EI']:subprocess.run([sys.executable,str(__file__),'--stage',stage],check=True,env=os.environ.copy())
    subprocess.run([sys.executable,str(HERE/'export_calibration.py')],check=True,env=os.environ.copy())
    save('chain_completed.json',dict(state='COMPLETE_STOPPED',seconds=time.monotonic()-start,MSRA=False,new_module_trained=False,Test=False,development=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['resource','chain','CFP','OCT','EI'],required=True);args=ap.parse_args()
    try:resource() if args.stage=='resource' else chain() if args.stage=='chain' else train(args.stage)
    except Exception:
        save(f'FAILED_{args.stage}_{time.time_ns()}.json',dict(stage=args.stage,traceback=traceback.format_exc(),no_automatic_retry=True));raise
