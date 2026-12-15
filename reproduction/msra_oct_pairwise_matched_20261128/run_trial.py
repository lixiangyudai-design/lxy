"""One fixed147-update OCT ranking arm paired to the unchanged historical CE control."""
from pathlib import Path
import argparse,copy,csv,hashlib,json,os,sys,time,traceback
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))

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

def run(arm,dest):
    import torch
    import torch.nn.functional as F
    import trainer as upstream
    from reproduce import seed_all
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    from reproduction.msra_scale_condition_control_20261031.mean_validation import evaluate_mean,preserve_rng
    from reproduction.shared_gate_control_20261019 import tensor_hash
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
    os.chdir(ROOT);torch.set_num_threads(4)
    assert os.environ.get('EI_USE_SDPA')=='1'
    p=read(OUT/'protocol.json');assert arm in p['arms']
    manifest=read(OUT/'input_manifest.json');sources={}
    for path,h in manifest.items():assert sha(path)==h,path;sources[path]=h
    for filename in ['protocol.json','input_manifest.json','run_trial.py']:
        sources[str(OUT/filename)]=sha(OUT/filename)
    gate=read('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/msra_pcv_wet_pairwise_native_probe_20261128/native_receipt.json')
    assert gate['state']=='NATIVE_CUDA_BF16_GRADIENT_CHECK_PASSED' and gate['parameter_updates']==0
    control_trace=read(Path(p['ce_control'])/'training_batch_trace.json')
    assert [item['step'] for item in control_trace]==list(range(1,148))
    cfg=read(p['original_config']);tp=cfg['training_params']
    assert tp==p['training_params'] and cfg['augmentation_params']==p['augmentation_params']
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt'];seed_all(p['seed'])
    cfg['paths']['output_root']=str(dest/'outputs');config=dest/'fusion_loss_control.json';save(config,cfg)
    paths=copy.deepcopy(cfg['paths']);paths.update(train_collection='mmc-amd_train_balance',val_collection='mmc-amd_val',config_path=str(config))
    audit={'pending':None,'step':0};init={};traces=[];losses=[];gradients=[];metadata=[];validation_capture={}
    def build(**kwargs):
        proc=build_control('A_MSRA',**kwargs);model=proc.model
        bundle=torch.load(p['initial_adapter_checkpoint'],map_location='cpu',weights_only=True)
        assert bundle['arm']=='A_MSRA' and bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256']
        model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
        init.update(base_state_sha256=tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.')),
            adapter_state_sha256=tensor_hash(model.smsa_adapters.state_dict().items()),parameters=sum(v.numel() for v in model.smsa_adapters.parameters()))
        assert init['base_state_sha256']==p['base_state_sha256'] and init['adapter_state_sha256']==p['initial_adapter_state_sha256']
        assert init['parameters']==198016
        def save_adapter(path):
            raw=proc.accelerator.unwrap_model(proc.model) if proc.accelerator else proc.model
            torch.save(dict(format='adapter_only_fixed_base_v1',arm=arm,seed=p['seed'],
                base_checkpoint=p['base_checkpoint'],base_checkpoint_sha256=p['base_checkpoint_sha256'],
                initial_adapter_sha256=p['initial_adapter_sha256'],source_hashes=sources,
                adapter_state={n:v.detach().cpu() for n,v in raw.smsa_adapters.state_dict().items()}),path)
        proc.save_model=save_adapter
        original_fit=proc.fit;original_backward=proc._backward
        work={'features':{},'scores':{},'labels':None,'total':None}
        def backward(original_loss):
            z=work['scores']['1'].float()
            assert z.shape==(8,4) and z.requires_grad
            indices={}
            for i,rid in enumerate(audit['pending']):
                indices.setdefault(rid,i)
            positions=list(indices.values())
            y=work['labels'].to(z.device)[positions]
            margin=(z[:,3]-z[:,2])[positions]
            a=margin[y==2];b=margin[y==3]
            pairs=a.numel()*b.numel()
            rank=F.softplus(a[None,:]-b[:,None]).mean() if pairs else z.new_zeros(())
            weight=p['rank_weight']
            total=original_loss+weight*rank if pairs else original_loss
            assert torch.isfinite(total)
            step=audit['step'];lr=proc.opt.get_lr()
            losses.append(dict(step=step,original_loss=float(original_loss.detach()),
                ranking_loss=float(rank.detach()),weighted_ranking_loss=weight*float(rank.detach()),
                total_loss=float(total.detach()),lr=lr,PCV=a.numel(),wet_AMD=b.numel(),pairs=pairs))
            metadata.append(dict(step=step,pcv=a.numel(),wet_amd=b.numel(),pairs=pairs,unique=len(positions)))
            original_backward(total);work['total']=total
        proc._backward=backward
        def fit(xs,ys,device,**kwargs):
            audit['step']+=1;step=audit['step'];assert step<=p['updates_per_arm']
            h=hashlib.sha256()
            for m in sorted(xs):h.update(xs[m].detach().cpu().contiguous().numpy().tobytes())
            entry=dict(step=step,ids=list(audit['pending']),labels=ys.cpu().tolist(),augmented_input_sha256=h.hexdigest())
            assert entry==control_trace[step-1],f'Augmented training input mismatch before update {step}'
            traces.append(entry)
            work['features']={};work['scores']={};work['labels']=ys
            handles=[]
            def capture_oct(module,args,out):
                assert '1' not in work['scores']
                work['scores']['1']=out
            handles.append(model.second_backbones['1'].fc.register_forward_hook(capture_oct))
            try:
                score,_=original_fit(xs,ys,device,**kwargs);total=work['total']
                for name,v in model.named_parameters():
                    if name.startswith('smsa_adapters.'):
                        assert v.grad is not None and torch.isfinite(v.grad).all()
                        if step in [1,2,147]:gradients.append(dict(step=step,parameter=name,gradient_norm=float(v.grad.norm())))
                    else:assert v.grad is None
            finally:
                for handle in handles:handle.remove()
                work['features']={};work['scores']={};work['labels']=None;work['total']=None
            return score,total
        proc.fit=fit
        return proc
    upstream.build_model=build
    original_predict=upstream.Predictor.predict
    def capture_predict(self,device):
        value=original_predict(self,device);validation_capture['single']=value;return value
    upstream.Predictor.predict=capture_predict
    class FixedTrainer(upstream.Trainer):
        def validate(self):
            super().validate()
            ids,scores,labels=validation_capture.pop('single')
            assert len(ids)==len(set(ids))==79
            raw=self.accelerator.unwrap_model(self.model.model)
            with preserve_rng():data,_=evaluate_mean(raw,self.val_loader,self.accelerator.device)
            assert np.array_equal(data['ids'],ids) and np.array_equal(data['labels'],labels)
            assert np.array_equal(data['single'],scores)
            if self.iteration==0:
                with np.load(Path(p['ce_control'])/'validation_step0000.npz',allow_pickle=False) as reference:
                    assert all(np.array_equal(data[k],reference[k]) for k in ['ids','labels','single','mean','counts'])
            metrics={kind:evaluate(data[kind],data['labels'])['metrics']['softmax'] for kind in ['single','mean']}
            save(dest/('validation_step%04d.json'%self.iteration),dict(step=self.iteration,time=now(),metrics=metrics,
                primary='fixed147 single; no validation checkpoint selection'))
            np.savez_compressed(dest/('validation_step%04d.npz'%self.iteration),**data)
            print(json.dumps(dict(arm=arm,validation_step=self.iteration,single_metrics=metrics['single'])),flush=True)
            if self.iteration>=p['updates_per_arm']:self.end=True
    t=FixedTrainer(paths,copy.deepcopy(cfg['training_params']),cfg['augmentation_params'],'-1')
    assert t.run_num==0 and t.inter_val==147 and t.accelerator.mixed_precision=='bf16'
    class AuditedLoader:
        def __init__(self,base):self.base=base
        def __iter__(self):
            for data in self.base:audit['pending']=list(data[0]);yield data
        def __getattr__(self,key):return getattr(self.base,key)
    t.train_loader=AuditedLoader(t.train_loader)
    save(dest/'initialization.json',dict(**init,arm=arm,seed=p['seed'],source_input_sha256=sources,
        initial_adapter_sha256=p['initial_adapter_sha256'],fresh_optimizer=True,additional_update_budget=p['updates_per_arm'],
        rank_weight=p['rank_weight'],optimizer_only_MSRA=True))
    t.train();assert t.iteration==audit['step']==p['updates_per_arm']
    t.model.save_model(str(dest/'endpoint147_adapter.pt'))
    raw=t.accelerator.unwrap_model(t.model.model)
    assert tensor_hash((n,v) for n,v in raw.state_dict().items() if not n.startswith('smsa_adapters.'))==init['base_state_sha256']
    end_hash=tensor_hash(raw.smsa_adapters.state_dict().items());assert end_hash!=init['adapter_state_sha256']
    assert all(sha(path)==h for path,h in sources.items())
    save(dest/'training_batch_trace.json',traces);save(dest/'batch_contrast_metadata.json',metadata)
    table(dest/'training_losses.csv',losses);save(dest/'training_gradient_probes.json',gradients)
    assert traces==control_trace,'Actual augmented batches not paired'
    raw.zero_grad(set_to_none=True);cp=dest/'endpoint147_adapter.pt'
    save(dest/'completed.json',dict(state='completed',time=now(),arm=arm,iterations=147,
        checkpoint=str(cp),checkpoint_sha256=sha(cp),base_state_unchanged=True,adapter_parameters_changed=True,
        source_inputs_unchanged=True,train_batches_paired=(arm!='CE_ONLY'),primary_endpoint=147,
        initial_adapter_state=init['adapter_state_sha256'],final_adapter_state=end_hash,no_test=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('arm',choices=['CE_SUPCON']);parser.parse_args();arm='CE_RANK'
    dest=OUT/'CE_SUPCON';dest.mkdir(exist_ok=False);save(dest/'started.json',dict(time=now(),pid=os.getpid(),arm=arm))
    start=time.monotonic()
    try:
        run(arm,dest);save(dest/'exit.json',dict(exit_code=0,seconds=time.monotonic()-start))
    except Exception:
        save(dest/'failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False));raise
