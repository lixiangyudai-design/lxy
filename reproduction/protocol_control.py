"""Independent historical-scheduler and gate-loss controls, validation only."""
import argparse
import copy
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
CONTROL=ROOT/'reproduction/protocol_controls_20261018'
MANIFEST=CONTROL/'design_manifest.json'
ARMS=['historical_cyclic_nll','cosine_legacy_gate_ce']
STAGES=['cfp','oct','fusion']

def read(path):return json.loads(Path(path).read_text())

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')

def stamp():return datetime.now().astimezone().isoformat()

def fingerprint(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def immutable_json(path,data):
    if path.exists() and read(path)!=data:raise RuntimeError(f'Refusing to rewrite a different plan: {path}')
    if not path.exists():save(path,data)

def flatten(data,prefix=''):
    result={}
    if isinstance(data,dict):
        for key,value in data.items():result.update(flatten(value,prefix+'/'+key))
    elif isinstance(data,list):
        for key,value in enumerate(data):result.update(flatten(value,prefix+'/'+str(key)))
    else:result[prefix]=data
    return result

def differences(a,b):
    a=flatten(a);b=flatten(b)
    return {key:{'baseline':a.get(key),'control':b.get(key)} for key in sorted(set(a)|set(b)) if a.get(key)!=b.get(key)}

def configure():
    base=read(ROOT/'reproduction/settings.json')
    output=ROOT.parent/'protocol_controls_20261018/outputs'
    train,val,test=base['collections']
    specs={};diffs={};baseline_hashes={}
    for stage in STAGES:
        baseline_hashes[stage]={'path':base['configs'][stage],'sha256':fingerprint(base['configs'][stage])}
    for arm in ARMS:
        stages=STAGES if arm=='historical_cyclic_nll' else ['fusion']
        paths={}
        for stage in stages:
            src=Path(base['configs'][stage]);paths[stage]=CONTROL/'configs'/arm/src.name
        for stage in stages:
            original=read(base['configs'][stage]);cfg=copy.deepcopy(original)
            cfg['paths']['output_root']=str(output/arm)
            tp=cfg['training_params']
            if arm=='historical_cyclic_nll':
                tp.update(lr=1e-5,lr_schedule='CyclicLR',schedule_params={'base_lr':1e-5,'max_lr':1e-3,'scale_fn':.8})
                if stage=='fusion':
                    tp['model_params']['pretrained_configs']=[str(paths[s]) for s in ['cfp','oct']]
                    tp['model_params']['pretrained_ckpts']=[str(output/arm/train/'Models'/val/paths[s].name) for s in ['cfp','oct']]
            else:tp['route_loss_impl']='legacy_ce_on_probs'
            delta=differences(original,cfg)
            for key in delta:
                allowed=key=='/paths/output_root'
                if arm=='historical_cyclic_nll':
                    allowed|=key in ['/training_params/lr','/training_params/lr_schedule'] or key.startswith('/training_params/schedule_params/') or (stage=='fusion' and key.startswith('/training_params/model_params/pretrained_'))
                else:allowed|=key=='/training_params/route_loss_impl'
                if not allowed:raise RuntimeError(f'Unexpected control difference: {arm} {stage} {key}')
            immutable_json(paths[stage],cfg)
            diffs[f'{arm}/{stage}']=delta
        specs[arm]={'stages':stages,'configs':{s:str(p) for s,p in paths.items()},'output_root':str(output/arm)}
    plan={'source_commit':base['source_commit'],'baseline_settings':str(ROOT/'reproduction/settings.json'),
          'baseline_configs':baseline_hashes,'foundation_checkpoint':base['base_checkpoint'],
          'seeds':[0,1,2],'collections':base['collections'],'arms':specs,'config_differences':diffs,
          'held_out_tests_for_control_arms':'not_run; compare validation before protocol lock',
          'historical_scheduler_factor':'Exact first-release CyclicLR config; default cycle_momentum=True changes actual momentum from constructor .95 to .9 then cycles with LR. This is a scheduler-policy factor, not LR-only.',
          'gate_loss_factor':'Cosine schedule and baseline same-seed CFP/OCT checkpoints retained; only gate CE(probabilities,target) replaces NLL(log probabilities,target)',
          'precision':{'cfp':'fp32','oct':'fp32','fusion':'bf16'},'attention_backend':'EI_USE_SDPA=1',
          'unchanged':['data splits','sampling/augmentation','batch8','448','all non-scheduler optimizer parameters','MoR/INT architecture','loss weights','route prior','detach','early stopping'],
          'server_auto_shutdown':False,'module_insertion':'deferred until protocol controls are reviewed'}
    immutable_json(MANIFEST,plan)
    print(json.dumps(plan,indent=2))

def get_config(arm,stage):
    if os.environ.get('EI_USE_SDPA')!='1':raise RuntimeError('Controls require the same EI_USE_SDPA=1 attention backend as the baseline')
    plan=read(MANIFEST);spec=plan['arms'][arm]
    if stage not in spec['stages']:raise ValueError('This arm reuses the existing baseline unimodal weights')
    for item in plan['baseline_configs'].values():
        if fingerprint(item['path'])!=item['sha256']:raise RuntimeError('Baseline configuration was modified after the control plan')
    os.environ['DINOV2_B_CKPT']=plan['foundation_checkpoint']
    path=Path(spec['configs'][stage]);cfg=read(path)
    return plan,path,cfg

def expected_output(plan,cfg_path,cfg,run):
    train,val,_=plan['collections']
    return Path(cfg['paths']['output_root'])/train/'Models'/val/cfg_path.name/f'runs_{run}'

def smoke(arm,stage,run):
    import torch
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    plan,path,cfg=get_config(arm,stage)
    seed_all(run);torch.set_num_threads(4)
    tp=cfg['training_params'];tp['num_workers']=0;tp['inter_val']=147
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],plan['collections'][0],cfg['paths']['mapping_path'],train=True)
    _,xs,ys=next(iter(loader));processor=build_model(tp['net'],tp,True,'mmc',run)
    precision=plan['precision'][stage]
    if precision=='bf16':
        from accelerate import Accelerator
        accelerator=Accelerator(mixed_precision='bf16')
        processor.model,processor.opt.optim=accelerator.prepare(processor.model,processor.opt.optim)
        processor.accelerator=accelerator
    processor.set_device([0]);processor.set_mode('train')
    before={n:p.detach().clone() for n,p in processor.model.named_parameters() if p.requires_grad}
    rows=[];torch.cuda.reset_peak_memory_stats()
    for step in range(2):
        lr=processor.opt.get_lr();momentum=processor.opt.optim.param_groups[0]['momentum']
        scores,loss=processor.fit(xs,ys,[0]);assert torch.isfinite(loss)
        rows.append({'step':step+1,'loss':float(loss.detach()),'lr_used':lr,'momentum_used':momentum,'output_shape':list(scores.shape)})
    none=bad=changed=0
    for name,param in processor.model.named_parameters():
        if not param.requires_grad:continue
        none+=param.grad is None
        bad+=param.grad is not None and not bool(torch.isfinite(param.grad).all())
        changed+=not torch.equal(before[name],param.detach())
    assert none==0 and bad==0 and changed>0
    result={'passed':True,'arm':arm,'stage':stage,'seed':run,'precision':precision,'batch_size':8,'resolution':448,'rows':rows,
            'grad_none':none,'nonfinite_grad':bad,'changed_parameter_tensors':changed,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
            'diagnostic_only':True,'formal_weights_saved':False}
    save(CONTROL/'smoke'/f'{arm}_{stage}_run{run}.json',result);print(json.dumps(result))

def train(arm,stage,run):
    import torch
    from trainer import Trainer
    from reproduce import seed_all
    plan,path,cfg=get_config(arm,stage)
    receipt_path=CONTROL/'completed'/arm/f'{stage}_run{run}.json'
    out=expected_output(plan,path,cfg,run)
    if receipt_path.exists() and (out/'best_model.pkl').exists():print(f'Skipping completed {arm}/{stage}/{run}');return
    if out.exists():raise RuntimeError(f'Partial output exists; upstream has no optimizer resume: {out}')
    for previous in range(run):
        if not (out.parent/f'runs_{previous}/best_model.pkl').exists():raise FileNotFoundError('Previous run must complete first')
    if stage=='fusion':
        for base in cfg['training_params']['model_params']['pretrained_ckpts']:
            if not (Path(base)/f'runs_{run}/best_model.pkl').is_file():raise FileNotFoundError(base)
    seed_all(run)
    paths=cfg['paths'];paths.update(train_collection=plan['collections'][0],val_collection=plan['collections'][1],config_path=str(path))
    precision=plan['precision'][stage];device='-1' if precision=='bf16' else '0'
    if precision=='bf16' and os.environ.get('ACCELERATE_MIXED_PRECISION')!='bf16':raise RuntimeError('Fusion requires the predeclared BF16 environment')
    class AuditedTrainer(Trainer):
        def validate(self):
            previous=self.metric
            super().validate()
            record={'iteration':self.iteration,'best_validation_mAP':float(self.metric),'is_best':bool(self.metric>previous),
                    'lr_next_step':self.model.opt.get_lr(),'momentum':self.model.opt.optim.param_groups[0]['momentum']}
            with (Path(self.out)/'protocol_validation_history.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if self.metric>previous:self.protocol_best_iteration=self.iteration
    parent_checkpoints=[]
    if stage=='fusion':
        for parent in cfg['training_params']['model_params']['pretrained_ckpts']:
            parent_path=Path(parent)/f'runs_{run}/best_model.pkl'
            parent_checkpoints.append({'path':str(parent_path),'sha256':fingerprint(parent_path)})
    source_paths=['nets/processor.py','nets/optimizer.py','nets/models.py','nets/ei_fusion.py','trainer.py','reproduction/protocol_control.py']
    receipt={'arm':arm,'stage':stage,'run_id':run,'seed':run,'state':'training','precision':precision,'config':str(path),
             'config_sha256':fingerprint(path),'output':str(out),'started_at':stamp(),'gate_loss':cfg['training_params'].get('route_loss_impl','nll'),
             'scheduler':cfg['training_params']['lr_schedule'],'same_seed_mor_source':parent_checkpoints,
             'source_sha256':{p:fingerprint(ROOT/p) for p in source_paths}}
    save(ROOT/'reproduction/current_training.json',receipt);save(CONTROL/'current_training.json',receipt)
    trainer=AuditedTrainer(paths,cfg['training_params'],cfg['augmentation_params'],device)
    if trainer.run_num!=run:raise RuntimeError('Unexpected run assignment')
    trainer.protocol_best_iteration=None
    receipt['actual_initial_momentum']=trainer.model.opt.optim.param_groups[0]['momentum']
    trainer.train()
    if not (out/'best_model.pkl').exists():raise RuntimeError('No best model saved')
    receipt.update(state='completed',completed_at=stamp(),iterations=trainer.iteration,best_validation_mAP=float(trainer.metric),
                   best_validation_iteration=trainer.protocol_best_iteration,early_stop_no_improve=trainer.no_improve,
                   elapsed_seconds=time.time()-trainer.start_time,checkpoint=str(out/'best_model.pkl'),checkpoint_sha256=fingerprint(out/'best_model.pkl'))
    save(receipt_path,receipt);save(ROOT/'reproduction/current_training.json',receipt);save(CONTROL/'current_training.json',receipt)
    print(json.dumps(receipt),flush=True)
    del trainer;gc.collect();torch.cuda.empty_cache()

def summarize():
    report={'created_at':stamp(),'metric':'best validation mAP selected by the original Trainer','test_set_used_for_controls':False,'server_auto_shutdown':False,'arms':{}}
    baseline=[read(ROOT/f'reproduction/completed/fusion_run{s}.json')['best_validation_mAP'] for s in range(3)]
    for arm in ['baseline_cosine_nll']+ARMS:
        values=baseline if arm=='baseline_cosine_nll' else [read(CONTROL/f'completed/{arm}/fusion_run{s}.json')['best_validation_mAP'] for s in range(3)]
        differences_=[v-b for v,b in zip(values,baseline)]
        report['arms'][arm]={'seeds':[0,1,2],'values':values,'mean':statistics.mean(values),'sample_std':statistics.stdev(values),
                             'paired_seed_differences_vs_baseline':differences_,'mean_difference_vs_baseline':statistics.mean(differences_)}
    report['selection']='Await review of validation results and protocol fidelity; do not automatically add modules or select by existing test metrics'
    save(CONTROL/'validation_comparison.json',report);print(json.dumps(report,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('configure');sub.add_parser('summarize')
    for name in ['train','smoke']:
        p=sub.add_parser(name);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--stage',choices=STAGES,required=True);p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    args=parser.parse_args()
    if args.command=='configure':configure()
    elif args.command=='summarize':summarize()
    elif args.command=='smoke':smoke(args.arm,args.stage,args.seed)
    else:train(args.arm,args.stage,args.seed)

if __name__=='__main__':main()
