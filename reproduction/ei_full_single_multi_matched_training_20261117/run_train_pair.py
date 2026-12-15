"""One fixed 1911+1911 original-EI comparison. No retry or Test path."""
from pathlib import Path
import os,sys,json,time,hashlib,random,csv,traceback,subprocess,copy,math,gc,argparse
os.environ.setdefault('EI_USE_SDPA','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ZERO=ROOT/'reproduction/ei_full_single_multi_zero_update_20261117'
BAG=ROOT/'reproduction/ei_module2_bag_consistent_revision_20261116'
sys.path[:0]=[str(ROOT),str(ZERO),str(BAG),str(ROOT/'reproduction/demo_metric_audit_20261022')]
import numpy as np
import torch
from trainable_bag_forward import TrainableBagForward
from bag_data import RecordOCTBags,collate_bags
from bag_forward import original_ei_loss_parts
from single_label_metrics import evaluate,CLASS_NAMES


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,z):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def statehash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def emit(z):print(json.dumps(z,ensure_ascii=True,allow_nan=False),flush=True)
def csvsave(p,rows):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def group(n):return '.'.join(n.split('.')[:2]) if n.startswith(('first_backbones.','second_backbones.','projs_cls.')) else 'route'
def seed():
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
def verify():
    p=read(HERE/'protocol_locked.json');src=ROOT/'reproduction'/p['upstream_run']
    for n,h in p['new_code_SHA256'].items():assert sha(HERE/n)==h,n
    for n,h in p['dependency_SHA256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['input_SHA256'].items():assert sha(src/n)==h,n
    old=read(src/'protocol_locked.json')
    for n,h in old['code_SHA256'].items():assert sha(ROOT/n)==h,n
    assert read(ZERO/'completed.json')['status']=='PASS_ZERO_UPDATE_ENGINEERING_PREFLIGHT'
    assert sha(ZERO/'completed.json')==p['preflight_completed_SHA256']
    return p,src
def record_trace(records):
    h=hashlib.sha256()
    for r in records:
        h.update(r['record_id'].encode());h.update(str(r['anchor_index']).encode())
        for t in [r['anchors'][0],r['oct_bag']]:
            t=t.contiguous();h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
    return dict(ids=[r['record_id'] for r in records],anchors=[r['anchor_index'] for r in records],
                counts=[len(r['oct_bag']) for r in records],augmented_input_SHA256=h.hexdigest())


def evaluate_endpoint(model,mode,cfg,src,out,step):
    from data import build_dataloader
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    training=model.training;model.eval()
    loader=build_dataloader(cfg['paths'],cfg['training_params'],cfg['augmentation_params'],'heldout122',str(src/'mapping.json'),False)
    bags=RecordOCTBags(loader.dataset)
    loader=torch.utils.data.DataLoader(bags,batch_size=8,shuffle=False,num_workers=0,collate_fn=collate_bags,
                                       generator=torch.Generator().manual_seed(0))
    wrapper=TrainableBagForward(model,False);values={k:[] for k in ['fused','CFP','OCT','route']};ids=[];labels=[];losses=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in loader:
            b=batch.to('cuda');z=wrapper(b,mode)
            for k,v in dict(fused=z[0],CFP=z[2][0],OCT=z[2][1],route=z[3]).items():values[k].append(v.float().cpu().numpy())
            ids.extend(b.record_ids);labels.extend(b.labels.cpu().tolist())
            losses.extend(torch.nn.functional.cross_entropy(z[0],b.labels,reduction='none').float().cpu().tolist())
    expected=[line.split('\t')[0] for line in (src/'collections/heldout122/anno.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    assert ids==expected and len(ids)==122
    arrays={k:np.concatenate(v) for k,v in values.items()};arrays.update(ids=np.asarray(ids),labels=np.asarray(labels,dtype=np.int64))
    assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind=='f')
    with (out/f'heldout_step{step:04d}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    m=evaluate(arrays['fused'],arrays['labels'])['metrics']['softmax']
    result=dict(step=step,N=122,correct=int((arrays['fused'].argmax(1)==arrays['labels']).sum()),
                fusion_CE=float(np.mean(losses)),metrics=m,probability_convention='softmax',class_order=list(CLASS_NAMES),
                output_SHA256=sha(out/f'heldout_step{step:04d}.npz'))
    save(out/f'metrics_step{step:04d}.json',result)
    model.train(training);random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
    emit(dict(phase='evaluation',mode=mode,step=step,correct=result['correct'],mAP=m['mAP'],F1=m['F1']))
    return result


def train_arm(mode):
    from data import build_dataloader
    from nets import build_model
    from nets.optimizer import Optimizer
    p,src=verify();out=HERE/('S_SINGLE' if mode=='single' else 'M_MEAN')
    out.mkdir(exist_ok=False)
    save(out/'started.json',dict(pid=os.getpid(),unix=time.time(),mode=mode,cap=1911))
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
    assert torch.cuda.is_bf16_supported()
    seed();started=time.monotonic()
    cfg=read(src/'configs/EI.json');cfg['paths']['image_root']=read(src/'runtime_verified.json')['image_root']
    base=build_dataloader(cfg['paths'],cfg['training_params'],cfg['augmentation_params'],'fit_balance',str(src/'mapping.json'),True).dataset
    proc=build_model(cfg['training_params']['net'],cfg['training_params'],False,'mmc',0);model=proc.model
    init=read(src/'stages/EI/initialization.json');allowed=set(init['trainable_names'])
    assert sorted(n for n,t in model.named_parameters() if t.requires_grad)==init['trainable_names']
    initial=statehash(model.state_dict());assert initial==init['initial_state_SHA256']
    frozen=statehash({n:t for n,t in model.state_dict().items() if n not in allowed});assert frozen==init['frozen_SHA256']
    assert sum(t.numel() for t in model.parameters() if t.requires_grad)==7099026
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert not any((isinstance(m,torch.nn.Dropout) and m.p>0) or getattr(m,'sample_drop_ratio',0)>0 for m in model.modules())
    split=read(src/'split_locked.json');fit=set(split['fit_ids']);held=set(split['holdout_ids'])
    assert len(base)==936 and set(r for r,y in base.lst)==fit and len(fit)==488 and not(fit&held)
    model.cuda().train();wrapper=TrainableBagForward(model,True)
    opt=Optimizer([model],copy.deepcopy(cfg['training_params']))
    for g in opt.optim.param_groups:g['params']=[t for t in g['params'] if t.requires_grad]
    names=[n for n,t in model.named_parameters() if t.requires_grad];params=[t for t in model.parameters() if t.requires_grad]
    save(out/'initialization.json',dict(initial_state_SHA256=initial,frozen_SHA256=frozen,trainable_parameters=7099026,
         trainable_tensors=790,mode=mode,microbatch=1,accumulated_records=8,activation_checkpointing=True,source_config=cfg))
    evaluate_endpoint(model,mode,cfg,src,out,0)
    loader=torch.utils.data.DataLoader(RecordOCTBags(base),batch_size=8,shuffle=True,num_workers=0,collate_fn=list,
                                       generator=torch.Generator().manual_seed(0))
    trace_ref=None
    if mode=='mean':
        assert read(HERE/'S_SINGLE/completed.json')['updates']==1911
        trace_ref=(HERE/'S_SINGLE/input_trace.jsonl').open(encoding='utf-8')
    steps=epoch=0;seen=set();zero_streak={group(n):0 for n in names};nonzero_lr_updates=0;ts=time.monotonic()
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    with (out/'training_loss.csv').open('x',encoding='utf-8',newline='') as f,(out/'input_trace.jsonl').open('x',encoding='utf-8') as tr:
        cols=['step','epoch','lr_before','loss','fusion','route','first_0','first_1','second_0','second_1','gradient_norm','seconds']
        writer=csv.DictWriter(f,cols);writer.writeheader()
        while steps<1911:
            epoch+=1
            for records in loader:
                assert len(records)==8
                ids={r['record_id'] for r in records};assert ids<=fit and not(ids&held);seen.update(ids)
                trace=record_trace(records);trace['step']=steps+1
                if trace_ref is not None:assert trace==json.loads(next(trace_ref)),('PAIRED_INPUT_MISMATCH',steps+1)
                tr.write(json.dumps(trace,ensure_ascii=True)+'\n')
                opt.optim.zero_grad(set_to_none=True);loss_parts={};loss_value=0.;lr=opt.get_lr()
                for record in records:
                    b=collate_bags([record]).to('cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        z=wrapper(b,mode);parts=original_ei_loss_parts(z,b.labels,cfg['training_params']);loss=sum(parts.values())
                    vals=torch.stack([v.detach().float() for v in parts.values()]).cpu().tolist()
                    assert all(math.isfinite(v) for v in vals),'Nonfinite loss before update'
                    for key,val in zip(parts,vals):loss_parts[key]=loss_parts.get(key,0.)+val/8
                    loss_value+=float(loss.detach())/8
                    (loss/8).backward()
                    del z,parts,loss,b
                assert all(t.grad is None for n,t in model.named_parameters() if n not in allowed),'Frozen gradient'
                assert all(t.grad is not None for t in params),'Missing original trainable gradient'
                ns=torch.stack([torch.linalg.vector_norm(t.grad.float()) for t in params])
                norms=ns.detach().cpu().tolist();assert all(math.isfinite(v) for v in norms),'Nonfinite gradient before update'
                norm=math.sqrt(sum(v*v for v in norms));assert norm>0
                by_group={}
                for n,v in zip(names,norms):by_group[group(n)]=by_group.get(group(n),0.)+v*v
                for key,v in by_group.items():
                    zero_streak[key]=zero_streak[key]+1 if v==0 else 0
                    assert zero_streak[key]<20,('Sustained zero group gradient',key)
                opt.g_step();opt.update_lr();steps+=1;nonzero_lr_updates+=int(lr>0)
                writer.writerow(dict(step=steps,epoch=epoch,lr_before=lr,loss=loss_value,gradient_norm=norm,seconds=time.monotonic()-ts,**loss_parts))
                if steps==1 or steps%32==0 or steps==1911:
                    f.flush();tr.flush();emit(dict(phase='training',mode=mode,step=steps,cap=1911,loss=loss_value,gradient_norm=norm,lr=lr,seconds=time.monotonic()-ts))
                if steps>=1911:break
    if trace_ref is not None:
        assert trace_ref.read()=='';trace_ref.close()
    assert len(seen)==488
    model.zero_grad(set_to_none=True)
    assert all(t.grad is None for t in model.parameters())
    assert all(torch.isfinite(t).all() for n,t in model.state_dict().items() if n in allowed),'Nonfinite endpoint'
    assert statehash({n:t for n,t in model.state_dict().items() if n not in allowed})==frozen,'Frozen state changed'
    final_hash=statehash(model.state_dict());assert final_hash!=initial
    endpoint=evaluate_endpoint(model,mode,cfg,src,out,1911)
    packed=dict(state={n:t.detach().cpu().clone() for n,t in model.state_dict().items() if n in allowed},
         reference_relative=str((src/'checkpoints/EI/runs_0/best_model.pkl').relative_to(ROOT)),
         reference_SHA256=p['input_SHA256']['checkpoints/EI/runs_0/best_model.pkl'],frozen_SHA256=frozen,
         full_state_SHA256=final_hash,mode=mode,updates=1911,selection='fixed terminal; no intermediate validation selection')
    with (out/'endpoint1911_delta.pt').open('xb') as f:torch.save(packed,f)
    # Save actual optimizer state separately. It is not used to retry or extend.
    with (out/'optimizer_terminal.pt').open('xb') as f:torch.save(opt.optim.state_dict(),f)
    reconstructed=torch.load(src/'checkpoints/EI/runs_0/best_model.pkl',map_location='cpu',weights_only=True)
    assert statehash({n:t for n,t in reconstructed.items() if n not in allowed})==frozen
    loaded=torch.load(out/'endpoint1911_delta.pt',map_location='cpu',weights_only=True)
    assert set(loaded['state'])==allowed
    reconstructed.update(loaded['state']);assert statehash(reconstructed)==final_hash,'Saved full-state reconstruction mismatch'
    del reconstructed,loaded,packed
    verify()
    done=dict(state='COMPLETE_FIXED_ENDPOINT',mode=mode,updates=1911,nonzero_lr_updates=nonzero_lr_updates,
         unique_fit_seen=488,fit_record_overlap_with_heldout=0,original_state_initial_SHA256=initial,
         original_frozen_state_unchanged=True,frozen_SHA256=frozen,final_state_SHA256=final_hash,
         checkpoint_SHA256=sha(out/'endpoint1911_delta.pt'),checkpoint_bytes=(out/'endpoint1911_delta.pt').stat().st_size,
         checkpoint_full_state_reconstruction='PASS',input_trace_SHA256=sha(out/'input_trace.jsonl'),
         loss_log_SHA256=sha(out/'training_loss.csv'),paired_inputs_verified_every_step=mode=='mean',
         metrics_endpoint_SHA256=sha(out/'metrics_step1911.json'),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         seconds=time.monotonic()-started,training_seconds=time.monotonic()-ts,Test=False,development79=False,
         heldout_role='reused development; never used in optimization',evaluation_steps=[0,1911])
    save(out/'completed.json',done);emit(dict(phase='arm_complete',**done))


def run_pair():
    p,src=verify()
    save(HERE/'job_started.json',dict(pid=os.getpid(),unix=time.time(),scope='ONE_FIXED_PAIRED_RUN',updates_each=1911))
    begin=time.monotonic()
    for mode in ('single','mean'):
        result=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'arm',mode],cwd=ROOT)
        if result.returncode!=0:raise RuntimeError(f'{mode} failed; stop, no retry or next arm')
    s=read(HERE/'S_SINGLE/completed.json');m=read(HERE/'M_MEAN/completed.json')
    assert s['original_state_initial_SHA256']==m['original_state_initial_SHA256']
    assert s['input_trace_SHA256']==m['input_trace_SHA256']
    assert s['updates']==m['updates']==1911
    a=list(csv.DictReader((HERE/'S_SINGLE/training_loss.csv').open()))
    b=list(csv.DictReader((HERE/'M_MEAN/training_loss.csv').open()))
    assert [r['lr_before'] for r in a]==[r['lr_before'] for r in b]
    save(HERE/'job_completed.json',dict(state='COMPLETE_BOTH_FIXED_ENDPOINTS',seconds=time.monotonic()-begin,
         identical_initialization=True,identical_input_trace=True,identical_learning_rate_trace=True,
         updates_each=1911,arms=2,seeds=1,Test=False,no_automatic_followup=True))
    emit(dict(phase='pair_complete',seconds=time.monotonic()-begin))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['pair','arm']);parser.add_argument('mode',nargs='?',choices=['single','mean'])
    args=parser.parse_args()
    try:
        if args.phase=='pair':run_pair()
        else:
            assert args.mode is not None;train_arm(args.mode)
    except Exception:
        save(HERE/f'FAILED_{time.time_ns()}.json',dict(state='STOP_NO_AUTOMATIC_RETRY',phase=args.phase,mode=args.mode,traceback=traceback.format_exc()))
        raise
