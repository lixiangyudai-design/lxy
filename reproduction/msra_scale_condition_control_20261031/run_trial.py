"""Three fixed147-update arms. No search, extension, Test or original edits."""
from pathlib import Path
import argparse,copy,csv,hashlib,json,os,sys,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=Path(__file__).resolve().parent
from reproduction.branch_diagnostic_20261019 import read,save,sha,now,measure
from reproduction.msra_scale_condition_control_20261031.model_control import build_control
from reproduction.msra_scale_condition_control_20261031.mean_validation import evaluate_mean,preserve_rng


def context():
    import torch
    from reproduce import seed_all
    os.chdir(ROOT);torch.set_num_threads(4)
    assert os.environ.get('EI_USE_SDPA')=='1'
    p=read(OUT/'protocol.json');settings=read(ROOT/'reproduction/settings.json')
    cfg=read(settings['configs']['fusion'])
    assert cfg['training_params']==p['training_params'] and cfg['augmentation_params']==p['augmentation_params']
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    history=read(ROOT/'reproduction/innovation_seed0_smsa_frozen_repair_20261019/screen/initialization.json')
    sources=dict(history['source_input_sha256'])
    for path,h in sources.items():assert sha(path)==h,path
    for name in ['run_trial.py','model_control.py','mean_validation.py','protocol.json','historical_start_val.npz']:
        path=OUT/name;sources[str(path)]=sha(path)
    for rel in ['reproduction/msra_crossmodal_scale_probe_20261031/crossmodal_scale_adapter.py',
                'reproduction/demo_metric_audit_20261022/single_label_metrics.py']:
        sources[str(ROOT/rel)]=sha(ROOT/rel)
    seed_all(0)
    return p,settings,cfg,sources


def preflight(dest):
    import torch
    import torch.nn.functional as F
    from data import build_dataloader
    from reproduction.shared_gate_control_20261019 import tensor_hash
    p,settings,cfg,sources=context();tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train',cfg['paths']['mapping_path'],False)
    picks=[next(i for i,r in enumerate(loader.dataset.lst) if r[1]==c) for c in ['no_amd','dry_amd','pcv','wet_amd']]
    data=[loader.dataset[i] for i in picks]
    xs={k:torch.from_numpy(np.stack([r[1][k] for r in data])).float().cuda() for k in (0,1)}
    y=torch.tensor([r[2] for r in data],device='cuda')
    proc=build_control('C_INT',tp['net'],tp,False,'mmc',0);model=proc.model.cuda().eval()
    base=tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))
    new=tensor_hash(model.smsa_adapters.state_dict().items())
    assert base==p['base_state_sha256']
    def forward(x):
        with torch.autocast('cuda',dtype=torch.bfloat16):return model(x)
    model._candidate_enabled=False
    with torch.inference_mode():reference=forward(xs)
    model._candidate_enabled=True;checks={}
    for arm in ['B_SELF','C_INT']:
        model._scale_condition=arm;result=forward(xs)
        assert torch.equal(result[0],reference[0]) and torch.equal(result[3],reference[3])
        assert all(torch.equal(result[i][k],reference[i][k]) for i in (1,2) for k in (0,1))
        loss=sum(F.cross_entropy(result[2][k].float(),y) for k in (0,1));loss.backward()
        for n,v in model.named_parameters():
            if n.startswith('smsa_adapters.'):
                assert v.grad is not None and torch.isfinite(v.grad).all()
            else:assert v.grad is None
        for a in model.smsa_adapters.values():
            assert a._last_pi.dtype==torch.float32
            assert torch.equal(a._last_pi,torch.full_like(a._last_pi,.25))
        checks[arm]=dict(initial_all_outputs_exact=True,controller_probability_dtype='float32',
                         initial_scales_exact_uniform=True,initial_gradients_present_finite=True)
        model.zero_grad(set_to_none=True);del result,loss
    model._scale_condition='C_INT';torch.cuda.reset_peak_memory_stats()
    result=forward({k:v.repeat(2,1,1,1,1) for k,v in xs.items()})
    loss=sum(F.cross_entropy(result[2][k].float(),y.repeat(2)) for k in (0,1));loss.backward()
    memory=dict(batch=8,repeated_four_cases=True,max_reserved_bytes=torch.cuda.max_memory_reserved(),
                max_allocated_bytes=torch.cuda.max_memory_allocated())
    model.zero_grad(set_to_none=True)
    assert tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))==base
    assert tensor_hash(model.smsa_adapters.state_dict().items())==new
    assert all(sha(path)==h for path,h in sources.items())
    save(dest/'passed.json',dict(state='passed',time=now(),checks=checks,base_state_sha256=base,
        new_initial_state_sha256=new,new_parameters=204968,batch8_memory=memory,optimizer_updates=0,
        source_input_sha256=sources,no_test=True))


def run_arm(arm,dest):
    import torch
    import trainer as upstream
    from reproduction.shared_gate_control_20261019 import tensor_hash
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
    p,settings,cfg,sources=context();pre=read(OUT/'preflight/passed.json')
    assert pre['state']=='passed'
    for path,h in pre['source_input_sha256'].items():assert sha(path)==h,path
    cfg['paths']['output_root']=str(dest/'outputs');config=dest/'fusion_control.json';save(config,cfg)
    paths=copy.deepcopy(cfg['paths']);paths.update(train_collection='mmc-amd_train_balance',val_collection='mmc-amd_val',config_path=str(config))
    capture={};init={};audit={'pending':None,'step':0};traces=[];gate_rows=[];grad_rows=[]
    def build(**kwargs):
        proc=build_control(arm,**kwargs);model=proc.model
        init.update(base_state_sha256=tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.')),
                    adapter_state_sha256=tensor_hash(model.smsa_adapters.state_dict().items()),
                    parameters=sum(v.numel() for v in model.smsa_adapters.parameters()))
        assert init['base_state_sha256']==p['base_state_sha256']
        if arm!='A_MSRA':assert init['adapter_state_sha256']==pre['new_initial_state_sha256']
        def save_adapter(path):
            raw=proc.accelerator.unwrap_model(proc.model) if proc.accelerator else proc.model
            torch.save(dict(format='adapter_only_fixed_base_v1',arm=arm,seed=0,
                base_checkpoint=p['base_checkpoint'],base_checkpoint_sha256=p['base_checkpoint_sha256'],
                base_state_sha256=p['base_state_sha256'],adapter_state={k:v.detach().cpu() for k,v in raw.smsa_adapters.state_dict().items()},
                sources=sources),path)
        proc.save_model=save_adapter
        original_fit=proc.fit
        def fit(xs,ys,device,**kw):
            audit['step']+=1;step=audit['step']
            h=hashlib.sha256()
            for k in sorted(xs):
                v=xs[k].detach().cpu().contiguous();h.update(v.numpy().tobytes())
            traces.append(dict(step=step,ids=list(audit['pending']),labels=ys.cpu().tolist(),
                               augmented_input_sha256=h.hexdigest()))
            score,loss=original_fit(xs,ys,device,**kw)
            raw=proc.accelerator.unwrap_model(proc.model) if proc.accelerator else proc.model
            for n,v in raw.named_parameters():
                if not n.startswith('smsa_adapters.'):assert v.grad is None
                else:assert v.grad is not None and torch.isfinite(v.grad).all()
            if step in (1,2,3,147):
                for n,v in raw.smsa_adapters.named_parameters():
                    grad_rows.append(dict(step=step,parameter=n,gradient_norm=float(v.grad.norm())))
            if arm!='A_MSRA':
                for key,a in raw.smsa_adapters.items():
                    for i,weights in enumerate(a._last_pi.tolist()):
                        gate_rows.append(dict(step=step,modality=key,record_id=audit['pending'][i],weights=weights))
            return score,loss
        proc.fit=fit
        return proc
    upstream.build_model=build
    original_predict=upstream.Predictor.predict
    def capture_predict(self,device):
        value=original_predict(self,device);capture['single']=value;return value
    upstream.Predictor.predict=capture_predict
    class FixedTrainer(upstream.Trainer):
        def validate(self):
            super().validate() # Retain legacy logging; primary endpoint is fixed147.
            ids,scores,labels=capture.pop('single')
            assert len(ids)==len(set(ids))==79
            raw=self.accelerator.unwrap_model(self.model.model)
            with preserve_rng():data,gates=evaluate_mean(raw,self.val_loader,self.accelerator.device)
            assert np.array_equal(data['ids'],ids) and np.array_equal(data['labels'],labels)
            assert np.array_equal(data['single'],scores),'Mean wrapper baseline differs from original Predictor'
            if self.iteration==0:
                historical=np.load(OUT/'historical_start_val.npz',allow_pickle=False)
                assert all(np.array_equal(v,historical[k]) for k,v in [('ids',np.array(ids)),('labels',labels),('scores',scores)])
                if arm!='A_MSRA':
                    a0=np.load(OUT/'A_MSRA/validation_step0000.npz',allow_pickle=False)
                    assert all(np.array_equal(data[k],a0[k]) for k in ['ids','labels','single','mean','counts'])
            metrics={kind:evaluate(data[kind],data['labels'])['metrics']['softmax'] for kind in ['single','mean']}
            save(dest/('validation_step%04d.json'%self.iteration),dict(step=self.iteration,time=now(),metrics=metrics,
                raw_single_metrics=measure(scores,labels),primary='fixed147 mean; no validation checkpoint selection'))
            np.savez_compressed(dest/('validation_step%04d.npz'%self.iteration),**data)
            save(dest/('validation_gates_step%04d.json'%self.iteration),gates)
            print(json.dumps(dict(validation_step=self.iteration,arm=arm,mean_metrics=metrics['mean'])),flush=True)
            if self.iteration>=147:self.end=True
    t=FixedTrainer(paths,copy.deepcopy(cfg['training_params']),cfg['augmentation_params'],'-1')
    assert t.run_num==0 and t.inter_val==147 and t.accelerator.mixed_precision=='bf16'
    class AuditedLoader:
        def __init__(self,base):self.base=base
        def __iter__(self):
            for data in self.base:
                audit['pending']=list(data[0]);yield data
        def __getattr__(self,key):return getattr(self.base,key)
    t.train_loader=AuditedLoader(t.train_loader)
    save(dest/'initialization.json',dict(**init,source_input_sha256=sources,
        initial_state_matches_preflight=True,formal_train_budget=147,endpoint_selection='fixed147',arm=arm))
    t.train();assert t.iteration==audit['step']==147
    t.model.save_model(str(dest/'endpoint147_adapter.pt'))
    raw=t.accelerator.unwrap_model(t.model.model)
    if arm=='C_INT':
        raw.eval();raw._context_roll=True
        with preserve_rng():diagnostic,gates=evaluate_mean(raw,t.val_loader,t.accelerator.device)
        raw._context_roll=False
        np.savez_compressed(dest/'context_roll147.npz',**diagnostic)
        save(dest/'context_roll147.json',dict(rule='roll only adapter context by1 within fixed val batches; original INT path intact',
            metrics={kind:evaluate(diagnostic[kind],diagnostic['labels'])['metrics']['softmax'] for kind in ['single','mean']},
            frozen=True,training_updates=0))
        save(dest/'context_roll147_gates.json',gates)
    assert tensor_hash((n,v) for n,v in raw.state_dict().items() if not n.startswith('smsa_adapters.'))==init['base_state_sha256']
    assert tensor_hash(raw.smsa_adapters.state_dict().items())!=init['adapter_state_sha256']
    assert all(sha(path)==h for path,h in sources.items())
    save(dest/'training_batch_trace.json',traces);save(dest/'training_gate_trace.json',gate_rows)
    save(dest/'training_gradient_probes.json',grad_rows)
    if arm!='A_MSRA':
        reference=read(OUT/'A_MSRA/training_batch_trace.json')
        assert traces==reference,'Paired actual augmented train batches differ'
    if arm=='C_INT':assert traces==read(OUT/'B_SELF/training_batch_trace.json')
    raw.zero_grad(set_to_none=True)
    cp=dest/'endpoint147_adapter.pt'
    save(dest/'completed.json',dict(state='completed',time=now(),arm=arm,iterations=147,
        checkpoint=str(cp),checkpoint_sha256=sha(cp),checkpoint_format='adapter_only_fixed_base_v1',
        base_state_unchanged=True,adapter_parameters_changed=True,source_inputs_unchanged=True,
        train_batches_paired_to_A=(arm!='A_MSRA'),no_test=True,primary_endpoint=147))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','A_MSRA','B_SELF','C_INT'])
    phase=parser.parse_args().phase;dest=OUT/phase
    assert not dest.exists(),'Existing phase; no automatic retry'
    dest.mkdir();start=time.monotonic();save(dest/'started.json',dict(time=now(),pid=os.getpid(),phase=phase))
    try:
        preflight(dest) if phase=='preflight' else run_arm(phase,dest)
        save(dest/'exit.json',dict(exit_code=0,elapsed_seconds=time.monotonic()-start))
    except Exception:
        save(dest/'failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False))
        raise
