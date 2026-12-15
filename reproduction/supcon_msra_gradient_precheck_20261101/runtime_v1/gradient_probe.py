"""Fixed four-batch MSRA gradient diagnostic. No optimizer or parameter update."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,os,sys,time,traceback
import numpy as np

HERE=Path(__file__).resolve().parent
TASK=HERE.parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
READS={}
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def checked(path,expected=None):
    path=Path(path);h=sha(path)
    if expected is not None:assert h==expected,(str(path),h,expected)
    READS[str(path)]=h
    return path
def read(path,expected=None):return json.loads(checked(path,expected).read_text(encoding='utf-8-sig'))
def save(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(path,rows):
    assert rows
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state_hash(items):
    import torch
    h=hashlib.sha256()
    for name,t in sorted(items):
        v=t.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def synthetic():
    import torch
    from reproduction.supcon_msra_gradient_precheck_20261101.supcon_loss import different_record_supcon
    torch.manual_seed(0);out=HERE/'synthetic';out.mkdir(exist_ok=False)
    cases=[]
    for name,labels,ids in [
        ('all_valid',[0,0,1,1],['a','b','c','d']),
        ('one_singleton',[0,0,1],['a','b','c']),
        ('no_positives',[0,1,2,3],['a','b','c','d']),
        ('duplicate_only_positive',[0,0,1],['a','a','c']),
        ('single_record',[0],['a']),
        ('dedup_with_other_positive',[0,0,0,1,1],['a','a','b','c','d'])]:
        x=torch.randn(len(labels),8,requires_grad=True);y=torch.tensor(labels)
        loss,meta=different_record_supcon(x,y,ids,.07)
        g=torch.autograd.grad(loss,x)[0]
        assert torch.isfinite(loss) and torch.isfinite(g).all()
        if meta['valid_anchors']==0:assert float(loss)==0 and torch.count_nonzero(g)==0
        else:assert float(g.norm())>0
        if name=='dedup_with_other_positive':assert torch.count_nonzero(g[1])==0
        cases.append(dict(case=name,loss=float(loss.detach()),gradient_norm=float(g.norm()),**meta))
    # Independent float64 arithmetic reference, where every anchor has a positive.
    x=torch.randn(4,7,requires_grad=True);y=torch.tensor([0,0,1,1]);ids=['a','b','c','d']
    loss,meta=different_record_supcon(x,y,ids,.07)
    a=x.detach().double().numpy();a=a/np.linalg.norm(a,axis=1,keepdims=True);s=a@a.T/.07
    reference=[]
    for i in range(4):
        others=[j for j in range(4) if j!=i];mx=max(s[i,j] for j in others)
        denom=mx+np.log(sum(np.exp(s[i,j]-mx) for j in others))
        pos=[j for j in others if int(y[j])==int(y[i])]
        reference.append(-np.mean([s[i,j]-denom for j in pos]))
    assert np.isclose(float(loss.detach()),float(np.mean(reference)),rtol=1e-5,atol=1e-5)
    save(out/'passed.json',dict(state='passed',time=now(),cases=cases,
        float64_reference=float(np.mean(reference)),torch_loss=float(loss.detach()),
        optimizer_instances=0,parameter_updates=0,models_loaded=0,autograd_calls=6))
    print('SYNTHETIC_PASS',flush=True)

def real():
    import torch
    from types import SimpleNamespace
    from data.dataset import BaseDataset,read_rgb_image
    from data.augmentation import OurAug
    from nets.processor import route_supervision_loss
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    from reproduction.supcon_msra_gradient_precheck_20261101.supcon_loss import different_record_supcon
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert read(HERE/'synthetic/passed.json')['state']=='passed'
    p=read(TASK/'fixed_probe_protocol.json');manifest=read(HERE/'runtime_manifest.json')
    for rel,h in manifest['source_SHA256'].items():checked(ROOT/rel,h)
    for filename,h in manifest['probe_SHA256'].items():checked(TASK/filename,h)
    original_sources=dict(READS)
    cfg=read(ROOT/'reproduction/msra_scale_condition_control_20261031/A_MSRA/fusion_control.json',manifest['config_SHA256'])
    tp=cfg['training_params'];assert tp['second_single_loss_weight']==1 and tp['first_single_loss_weight']==.3
    assert tp['mm_loss_weight']==1 and tp['route_sup_loss_weight']==.1 and tp['prior_gaps']==[1,.001]
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json')
    train={}
    annotation=checked(ROOT/'datasplit/mmc-amd_train_balance/anno.txt')
    for line in annotation.read_text().splitlines():
        rid,label=line.split('\t');assert rid not in train or train[rid]==mapping[label];train[rid]=mapping[label]
    assert len(train)==610
    assert len(p['batches'])==4
    for b in p['batches']:
        assert len(b['record_ids'])==len(b['labels'])==8
        assert all(train[rid]==label for rid,label in zip(b['record_ids'],b['labels']))
    checked(p['base_checkpoint'],p['base_checkpoint_sha256']);checked(p['adapter_remote'],p['adapter_sha256'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no substitute CPU model run')
    torch.cuda.manual_seed_all(0)
    free,total=torch.cuda.mem_get_info()
    if free<5*1024**3:raise RuntimeError('Less than5GiB GPU free; no process stopped')
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    started=now();t0=time.monotonic()
    out=HERE/'real';out.mkdir(exist_ok=False)
    save(out/'started.json',dict(time=started,pid=os.getpid(),scope='four fixed train batches; no optimizer',
        adapter_sha256=p['adapter_sha256'],protocol_sha256=sha(TASK/'fixed_probe_protocol.json')))
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model=proc.model
    compact=torch.load(p['adapter_remote'],map_location='cpu',weights_only=True)
    assert compact['arm']=='A_MSRA' and compact['base_checkpoint_sha256']==p['base_checkpoint_sha256']
    model.smsa_adapters.load_state_dict(compact['adapter_state'],strict=True)
    assert all(v.requires_grad==n.startswith('smsa_adapters.') for n,v in model.named_parameters())
    assert sum(v.numel() for v in model.smsa_adapters.parameters())==198016
    assert all(torch.count_nonzero(a.up.weight)>0 for a in model.smsa_adapters.values())
    base_before=state_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))
    adapter_before=state_hash(model.smsa_adapters.state_dict().items())
    assert base_before=='b3c16dd016cbcefcc24ae6d3bf3916d289b28e8214afd41511903959ed6217a5'
    model=model.cuda().eval();model.zero_grad(set_to_none=True)
    assert all(not m.training for m in model.modules())
    pairs=list(model.smsa_adapters.named_parameters());parameters=[v for _,v in pairs]
    handles=[];vectors={};scalar_rows=[];parameter_rows=[];comparison_rows=[];batch_checks=[]
    helper=SimpleNamespace(augs={m:OurAug({'size_h':448,'size_w':448}) for m in (0,1)})
    image_root=Path(cfg['paths']['image_root']).resolve();image_reads=[];autograd_calls=0
    torch.cuda.reset_peak_memory_stats()
    def forward(xs):
        with torch.autocast('cuda',dtype=torch.bfloat16):return model(xs)
    def flatten(result):
        d={'fused':result[0].detach().float().cpu(),'route':result[3].detach().float().cpu()}
        for stage in (1,2):
            for m in (0,1):d[f'{stage}_{m}']=result[stage][m].detach().float().cpu()
        return d
    try:
        for batch in p['batches']:
            slot=batch['historical_step'];ids=batch['record_ids'];labels=batch['labels'];images={0:[],1:[]}
            for rid in ids:
                raw=rid.split(',');assert len(raw)==2
                for m in (0,1):
                    path=(image_root/sorted(raw[m].split())[0]).resolve()
                    assert path.is_relative_to(image_root)
                    image_reads.append(str(path))
                    images[m].append(BaseDataset.aug_img(helper,read_rgb_image(path),m)[None])
            xs={m:torch.from_numpy(np.stack(v)).float().contiguous().cuda() for m,v in images.items()}
            y=torch.tensor(labels,device='cuda',dtype=torch.long)
            input_sha={str(m):hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for m,x in xs.items()}
            reference=forward(xs);reference=flatten(reference)
            capture={}
            for m in ('0','1'):
                def hook(module,args,key=m):
                    assert key not in capture
                    capture[key]=args[0]
                handles.append(model.second_backbones[m].fc.register_forward_pre_hook(hook))
            result=forward(xs)
            for h in handles:h.remove()
            handles.clear()
            current=flatten(result)
            assert all(torch.equal(reference[k],current[k]) for k in reference),'Loss-only hook changed outputs'
            assert all(h.shape==(8,768) and h.requires_grad and h.grad_fn is not None for h in capture.values())
            ce={m:torch.nn.functional.cross_entropy(result[2][int(m)].float(),y) for m in ('0','1')}
            sc={};metadata={}
            for m in ('0','1'):sc[m],metadata[m]=different_record_supcon(capture[m],y,ids,p['temperature'])
            fused_ce=torch.nn.functional.cross_entropy(result[0].float(),y)
            first_ce=sum(torch.nn.functional.cross_entropy(result[1][m].float(),y) for m in (0,1))
            perf=torch.stack([torch.nn.functional.cross_entropy(result[2][m].float(),y,reduction='none') for m in (0,1)])
            target=(perf*torch.tensor([1.,.001],device='cuda')[:,None]).argmin(0).detach()
            router_loss=route_supervision_loss(result[3].float(),target,'nll')
            assert not fused_ce.requires_grad and not first_ce.requires_grad and not router_loss.requires_grad
            original_loss=ce['0']+ce['1']+.3*first_ce+fused_ce+.1*router_loss
            grads={}
            for kind,branch,loss in [('CE','0',ce['0']),('CE','1',ce['1']),('SC','0',sc['0']),('SC','1',sc['1'])]:
                assert metadata[branch]['valid_anchors']>0 and torch.isfinite(loss)
                gg=torch.autograd.grad(loss,parameters+[capture[branch]],allow_unused=True,retain_graph=True)
                autograd_calls+=1
                assert gg[-1] is not None and torch.isfinite(gg[-1]).all() and gg[-1].norm()>0
                arrays=[]
                for (name,v),g in zip(pairs,gg[:-1]):
                    own=name.startswith(branch+'.')
                    assert (g is not None)==own,(kind,branch,name)
                    if g is not None:assert torch.isfinite(g).all()
                    a=(torch.zeros_like(v) if g is None else g).detach().float().cpu().numpy().reshape(-1).copy()
                    arrays.append(a)
                    parameter_rows.append(dict(batch=slot,objective=kind,loss_branch=branch,parameter=name,
                        numel=v.numel(),grad_present=g is not None,gradient_norm=float(np.linalg.norm(a.astype('float64')))))
                vector=np.concatenate(arrays);assert np.linalg.norm(vector)>0
                key=kind+'_'+branch;grads[key]=vector;vectors[f'b{slot}_{key}']=vector
                scalar_rows.append(dict(batch=slot,objective=kind,branch=branch,loss=float(loss.detach()),
                    gradient_norm=float(np.linalg.norm(vector.astype('float64'))),CLS_gradient_norm=float(gg[-1].norm()),
                    valid_contrast_anchors=metadata[branch]['valid_anchors'],
                    unique_contrast_records=metadata[branch]['unique_records']))
            full_grad=torch.autograd.grad(original_loss,parameters,allow_unused=True)
            autograd_calls+=1
            actual=np.concatenate([g.detach().float().cpu().numpy().reshape(-1) for g in full_grad])
            ce_sum=grads['CE_0']+grads['CE_1'];sc_mean=(grads['SC_0']+grads['SC_1'])/2
            assert np.allclose(actual,ce_sum,rtol=1e-6,atol=1e-7)
            for group in ['all','0','1','0.down','0.smsa','0.up','1.down','1.smsa','1.up']:
                mask=np.concatenate([np.full(v.numel(),group=='all' or name.startswith(group+'.'),dtype=bool) for name,v in pairs])
                a=ce_sum[mask].astype('float64');b=sc_mean[mask].astype('float64')
                an=float(np.linalg.norm(a));bn=float(np.linalg.norm(b));dot=float(a@b)
                comparison_rows.append(dict(batch=slot,group=group,CE_norm=an,SC_norm=bn,dot=dot,
                    cosine=dot/(an*bn) if an*bn else None,SC_to_CE_norm_ratio=bn/an if an else None))
            assert all(v.grad is None for v in model.parameters())
            model.zero_grad(set_to_none=True)
            batch_checks.append(dict(batch=slot,ids=ids,labels=labels,metadata=metadata,input_sha256=input_sha,
                outputs_exact_with_hook=True,live_CLS_requires_grad=True,
                fused_first_router_losses_detached=True,original_loss=float(original_loss.detach()),
                original_gradient_matches_aux_CE=True,accumulated_parameter_grads_all_None=True))
            save(out/f'batch{slot}_receipt.json',batch_checks[-1])
            del result,reference,current,capture,ce,sc,original_loss,full_grad,gg,loss,xs,y
            print('REAL_BATCH_PASS',slot,flush=True)
        model.zero_grad(set_to_none=True)
        base_after=state_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))
        adapter_after=state_hash(model.smsa_adapters.state_dict().items())
        assert base_before==base_after and adapter_before==adapter_after
        assert all(v.grad is None for v in model.parameters()) and all(not m.training for m in model.modules())
        for path,h in READS.items():assert sha(path)==h,path
        table(out/'gradient_norms.csv',scalar_rows)
        table(out/'per_parameter_gradients.csv',parameter_rows)
        table(out/'gradient_cosines.csv',comparison_rows)
        np.savez_compressed(out/'gradient_vectors.npz',**vectors)
        save(out/'state_integrity.json',dict(base_before=base_before,base_after=base_after,
            adapter_before=adapter_before,adapter_after=adapter_after,original_and_adapter_unchanged=True,
            parameters_and_buffers_included=True,all_parameter_grads_cleared=True,all_modules_eval=True,
            source_and_checkpoint_hashes_unchanged=True))
        save(out/'input_manifest.json',dict(files=READS,selected_train_image_reads=image_reads,
            source_files_checked_before_import=original_sources))
        save(out/'completed.json',dict(state='passed',time=now(),seconds=time.monotonic()-t0,
            started=started,batches=4,temperature=p['temperature'],autograd_calls=autograd_calls,
            optimizer_instances=0,parameter_updates=0,validation_access=0,test_access=0,
            model_forward_calls=8,new_parameters=0,
            gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
            max_reserved_bytes=torch.cuda.max_memory_reserved(),max_allocated_bytes=torch.cuda.max_memory_allocated(),
            original_and_adapter_state_unchanged=True,original_output_hook_equivalence=True,
            scope='Fixed4 train batches, deterministic single-image preprocessing, no bag/validation metrics'))
        print('REAL_PRECHECK_PASS',flush=True)
    finally:
        for h in handles:h.remove()
        model.zero_grad(set_to_none=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['synthetic','real']);args=parser.parse_args()
    try:synthetic() if args.phase=='synthetic' else real()
    except Exception as exc:
        path=HERE/f'{args.phase}_failed.json'
        if not path.exists():save(path,dict(state='failed',phase=args.phase,time=now(),error=repr(exc),traceback=traceback.format_exc(),parameter_updates=0))
        raise
