"""Fixed two-arm147-update input-aggregation control; no new module/loss."""
from pathlib import Path
import copy,csv,hashlib,json,os,sys,time,traceback,types,argparse
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT))

def now():
    import datetime
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def table(p,rows):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def setup():
    import torch
    from reproduce import seed_all
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    from reproduction.shared_gate_control_20261019 import tensor_hash
    os.chdir(ROOT);torch.set_num_threads(4);seed_all(0)
    assert os.environ.get('EI_USE_SDPA')=='1'
    p=read(OUT/'protocol.json');sources=read(OUT/'input_manifest.json')
    for path,h in sources.items():assert sha(path)==h,path
    for n in ['protocol.json','input_manifest.json','run_trial.py','bag_path.py','run_serial.py','historical_start_val.npz']:
        sources[str(OUT/n)]=sha(OUT/n)
    cfg=read(p['original_config']);assert cfg['training_params']==p['training_params']
    assert cfg['augmentation_params']==p['augmentation_params']
    os.environ['DINOV2_B_CKPT']=cfg['training_params']['dinov2_b_ckpt']
    def build(**kwargs):
        proc=build_control('A_MSRA',**kwargs);model=proc.model
        bundle=torch.load(p['initial_adapter_checkpoint'],map_location='cpu',weights_only=True)
        assert bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256']
        model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
        assert tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))==p['base_state_sha256']
        assert tensor_hash(model.smsa_adapters.state_dict().items())==p['initial_adapter_state_sha256']
        return proc
    return p,cfg,sources,build

def preflight():
    import torch
    import torch.nn.functional as F
    from data import build_dataloader
    from bag_path import TaggedDataset,prepare_views,bag_forward
    from reproduction.msra_scale_condition_control_20261031.mean_validation import evaluate_mean,preserve_rng
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest=OUT/'preflight';dest.mkdir(exist_ok=False);start=time.monotonic()
    save(dest/'started.json',dict(time=now(),pid=os.getpid(),updates=0))
    p,cfg,sources,build=setup();tp=cfg['training_params']
    proc=build(model_name=tp['net'],training_params=tp,training=False,dataset_type='mmc',run_num=0)
    assert not hasattr(proc,'opt');model=proc.model.cuda().eval();before=tensor_hash(model.state_dict().items())
    val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
    with preserve_rng():old,_=evaluate_mean(model,val,torch.device('cuda'))
    ref=dict(np.load(OUT/'historical_start_val.npz',allow_pickle=False))
    assert all(np.array_equal(old[k],ref[k]) for k in ['ids','labels','counts','single','mean'])
    rows=[];idsall=[];outputs=[]
    with preserve_rng(),torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for ids,xs,y in val:
            xs={k:v.float().cuda() for k,v in xs.items()}
            selected=[{1:sorted(str(rid).split(',')[1].split())[0]} for rid in ids]
            bag=prepare_views(ids,selected,xs,val.dataset,0)
            result,_=bag_forward(model,model.forward,xs,bag)
            idsall+=list(ids);outputs.append(result[0].float().cpu().numpy())
    logits=np.concatenate(outputs);assert np.array_equal(idsall,ref['ids']) and np.array_equal(logits,ref['mean'])
    train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],True)
    train.dataset.__class__=TaggedDataset
    ids,xs,y=next(iter(train));selected=[rid.selected for rid in ids];assert all(s is not None for s in selected)
    xs={k:v.float().cuda() for k,v in xs.items()};y=y.cuda()
    bag=prepare_views(ids,selected,xs,train.dataset,1);assert bag['views'],'No multiOCT in diagnostic batch'
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        result,info=bag_forward(model,model.forward,xs,bag,retain=True)
        loss=sum(F.cross_entropy(result[2][m],y) for m in [0,1])
    loss.backward()
    for n,v in model.named_parameters():
        if n.startswith('smsa_adapters.'):
            assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.norm()>0
            rows.append(dict(parameter=n,gradient_norm=float(v.grad.norm())))
        else:assert v.grad is None
    view_grad=[]
    for slot,v in enumerate(info['view_cls']):
        assert v.grad is not None and torch.isfinite(v.grad).all()
        for i,paths in enumerate(bag['paths']):
            valid=slot==0 or slot-1<len(bag['rest'][i])
            if valid:assert v.grad[i].norm()>0
            view_grad.append(dict(slot=slot,row=i,used=valid,gradient_norm=float(v.grad[i].norm())))
    model.zero_grad(set_to_none=True);after=tensor_hash(model.state_dict().items());assert before==after
    assert all(sha(path)==h for path,h in sources.items())
    table(dest/'MSRA_gradient.csv',rows);table(dest/'OCT_view_gradients.csv',view_grad)
    save(dest/'passed.json',dict(state='passed',time=now(),seconds=time.monotonic()-start,
        historical_single_mean_exact=True,new_differentiable_bag_logits_exact=True,val_records=79,
        single_OCT_records=42,gradient_batch_counts=info['counts'],gradient_parameters=28,
        nonzero_finite_MSRA_and_each_used_OCT_view=True,all_base_grad_None=True,all_state_unchanged=True,
        before_state=before,after_state=after,optimizer_instances=0,updates=0,backwards=1,
        max_reserved_bytes=torch.cuda.max_memory_reserved(),no_test=True))
    print('PREFLIGHT_PASS',flush=True)

def train(arm):
    import torch
    import trainer as upstream
    from bag_path import TaggedDataset,prepare_views,bag_forward
    from reproduction.msra_scale_condition_control_20261031.mean_validation import evaluate_mean,preserve_rng
    from reproduction.shared_gate_control_20261019 import tensor_hash
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
    p,cfg,sources,basebuild=setup();dest=OUT/arm
    assert arm in p['arms'] and read(OUT/'formal_launch_review.json')['state']=='PASS'
    assert read(OUT/'preflight/passed.json')['state']=='passed'
    audit={};traces=[];losses=[];gradients=[];step=0;init={};captured={}
    original_loader=upstream.build_dataloader
    def tagged_loader(*args,**kwargs):
        loader=original_loader(*args,**kwargs)
        if kwargs.get('train',False):loader.dataset.__class__=TaggedDataset
        return loader
    upstream.build_dataloader=tagged_loader
    def build(**kwargs):
        proc=basebuild(**kwargs);model=proc.model;original_forward=model.forward
        init.update(base_state_sha256=p['base_state_sha256'],adapter_state_sha256=p['initial_adapter_state_sha256'],parameters=198016)
        original_fit=proc.fit
        def fit(xs,ys,device,**kw):
            nonlocal step
            step+=1;assert step<=147
            h=hashlib.sha256()
            for k in sorted(xs):h.update(xs[k].detach().cpu().contiguous().numpy().tobytes())
            record=dict(step=step,ids=audit['ids'],labels=ys.tolist(),selected_paths=[{str(k):v for k,v in s.items()} for s in audit['selected']],shared_augmented_sha256=h.hexdigest())
            # Generate extra inputs in both arms to verify matched input opportunities;
            # SINGLE does not forward them. No effect on shared training RNG.
            gpu={k:v.float().to(proc.accelerator.device) for k,v in xs.items()}
            bag=prepare_views(audit['ids'],audit['selected'],gpu,audit['dataset'],step)
            record['extra_augmentation']=bag['augmentation'];record['OCT_counts']=list(map(len,bag['paths']))
            traces.append(record);audit['bag']=bag
            before_lr=proc.opt.get_lr();result,loss=original_fit(xs,ys,device,**kw)
            assert torch.isfinite(loss)
            for n,v in model.named_parameters():
                if n.startswith('smsa_adapters.'):
                    assert v.grad is not None and torch.isfinite(v.grad).all()
                    if step in [1,2,147]:gradients.append(dict(step=step,parameter=n,gradient_norm=float(v.grad.norm())))
                else:assert v.grad is None
            losses.append(dict(step=step,total_loss=float(loss.detach()),lr=before_lr,mean_OCT_count=float(np.mean(record['OCT_counts']))))
            audit.pop('bag');return result,loss
        proc.fit=fit
        if arm=='BAG_MEAN':
            def forward(self,xs):
                if self.smsa_adapters.training and 'bag' in audit:return bag_forward(self,original_forward,xs,audit['bag'])[0]
                return original_forward(xs)
            model.forward=types.MethodType(forward,model)
        def save_adapter(path):
            raw=proc.accelerator.unwrap_model(proc.model) if proc.accelerator else proc.model
            torch.save(dict(format='adapter_only_fixed_base_v1',arm=arm,seed=0,base_checkpoint=p['base_checkpoint'],
                base_checkpoint_sha256=p['base_checkpoint_sha256'],initial_adapter_sha256=p['initial_adapter_sha256'],source_hashes=sources,
                adapter_state={n:v.detach().cpu() for n,v in raw.smsa_adapters.state_dict().items()}),path)
        proc.save_model=save_adapter;return proc
    upstream.build_model=build
    original_predict=upstream.Predictor.predict
    def predict(self,device):
        result=original_predict(self,device);captured['single']=result;return result
    upstream.Predictor.predict=predict
    class FixedTrainer(upstream.Trainer):
        def validate(self):
            super().validate();ids,scores,y=captured.pop('single')
            raw=self.accelerator.unwrap_model(self.model.model)
            with preserve_rng():data,_=evaluate_mean(raw,self.val_loader,self.accelerator.device)
            assert np.array_equal(ids,data['ids']) and np.array_equal(y,data['labels']) and np.array_equal(scores,data['single'])
            if self.iteration==0:
                with np.load(OUT/'historical_start_val.npz',allow_pickle=False) as ref:
                    assert all(np.array_equal(data[k],ref[k]) for k in ['ids','labels','counts','single','mean'])
            mm={k:evaluate(data[k],data['labels'])['metrics']['softmax'] for k in ['single','mean']}
            save(dest/f'validation_step{self.iteration:04d}.json',dict(step=self.iteration,time=now(),metrics=mm,primary='fixed147 mean'))
            np.savez_compressed(dest/f'validation_step{self.iteration:04d}.npz',**data)
            print(json.dumps(dict(arm=arm,step=self.iteration,mean_metrics=mm['mean'])),flush=True)
            if self.iteration>=147:self.end=True
    cfg['paths']['output_root']=str(dest/'outputs');config=dest/'fusion_aggregation_control.json';save(config,cfg)
    paths=copy.deepcopy(cfg['paths']);paths.update(train_collection='mmc-amd_train_balance',val_collection='mmc-amd_val',config_path=str(config))
    t=FixedTrainer(paths,copy.deepcopy(cfg['training_params']),cfg['augmentation_params'],'-1')
    assert t.run_num==0 and t.inter_val==147 and t.accelerator.mixed_precision=='bf16'
    class AuditedLoader:
        def __init__(self,base):self.base=base
        def __iter__(self):
            for ids,xs,y in self.base:
                selected=[r.selected for r in ids];assert all(s is not None for s in selected)
                audit.update(ids=[str(r) for r in ids],selected=selected,dataset=self.base.dataset)
                yield ids,xs,y
        def __getattr__(self,key):return getattr(self.base,key)
    t.train_loader=AuditedLoader(t.train_loader)
    save(dest/'initialization.json',dict(**init,arm=arm,seed=0,source_input_sha256=sources,fresh_optimizer=True,
        initial_adapter_sha256=p['initial_adapter_sha256'],additional_updates=147,only_MSRA_trainable=True))
    torch.cuda.reset_peak_memory_stats();t.train();assert step==t.iteration==147
    t.model.save_model(str(dest/'endpoint147_adapter.pt'));raw=t.accelerator.unwrap_model(t.model.model)
    assert tensor_hash((n,v) for n,v in raw.state_dict().items() if not n.startswith('smsa_adapters.'))==p['base_state_sha256']
    end_hash=tensor_hash(raw.smsa_adapters.state_dict().items());assert end_hash!=p['initial_adapter_state_sha256']
    assert all(sha(path)==h for path,h in sources.items())
    save(dest/'training_batch_trace.json',traces);table(dest/'training_losses.csv',losses);save(dest/'training_gradient_probes.json',gradients)
    if arm=='BAG_MEAN':assert traces==read(OUT/'SINGLE/training_batch_trace.json'),'Actual batches, anchors or augmentation not paired'
    raw.zero_grad(set_to_none=True);cp=dest/'endpoint147_adapter.pt'
    save(dest/'completed.json',dict(state='completed',time=now(),arm=arm,iterations=147,checkpoint=str(cp),checkpoint_sha256=sha(cp),
        base_state_unchanged=True,adapter_parameters_changed=True,source_inputs_unchanged=True,actual_batches_paired=arm=='BAG_MEAN',
        final_adapter_state=end_hash,max_reserved_bytes=torch.cuda.max_memory_reserved(),no_test=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','SINGLE','BAG_MEAN']);phase=parser.parse_args().phase
    dest=OUT/phase if phase!='preflight' else OUT/'preflight'
    if phase!='preflight':dest.mkdir(exist_ok=False);save(dest/'started.json',dict(time=now(),pid=os.getpid(),arm=phase))
    start=time.monotonic()
    try:
        preflight() if phase=='preflight' else train(phase)
        save(dest/'exit.json',dict(exit_code=0,seconds=time.monotonic()-start))
    except Exception:
        if dest.exists():save(dest/'failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False))
        raise
