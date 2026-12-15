"""MMC-AMD / DINOv2-B reproduction controller.

Uses original EI model, losses, optimizer, schedule and Trainer. Portability
repairs are documented separately. Diagnostic weights are never formal outputs.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
SETTINGS=ROOT/'reproduction/settings.json'
UNI_NAMES=[f'mmc_dinov2_b_modal{i}_sgd_mor3_448.json' for i in [0,1]]
FUSION_NAME='mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json'
COLLECTIONS=('mmc-amd_train_balance','mmc-amd_val','mmc-amd_test')


def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')


def configure(args):
    image_root=Path(args.image_root).resolve()
    if not (image_root/'cfp-448x448').is_dir() or not (image_root/'oct').is_dir():
        raise ValueError('image-root must contain cfp-448x448/ and oct/')
    weight=Path(args.base_checkpoint).resolve()
    if not weight.is_file():raise FileNotFoundError(weight)
    output=Path(args.output_root).resolve()
    runtime=ROOT/'runtime_configs'
    runtime.mkdir(exist_ok=True)
    specs=[('cfp','configs_uni',UNI_NAMES[0]),('oct','configs_uni',UNI_NAMES[1]),('fusion','configs_mul',FUSION_NAME)]
    paths={}
    for stage,sub,name in specs:
        cfg=json.loads((ROOT/sub/name).read_text())
        cfg['paths'].update({'image_root':str(image_root),'collection_root':str(ROOT/'datasplit'),
                            'mapping_path':str(ROOT/'datasplit/mapping_mmc-amd.json'),'output_root':str(output)})
        tp=cfg['training_params']
        tp['dinov2_b_ckpt']=str(weight)
        tp['num_workers']=args.workers
        if stage=='fusion':
            tp['model_params']['pretrained_configs']=[str(runtime/n) for n in UNI_NAMES]
            tp['model_params']['pretrained_ckpts']=[str(output/COLLECTIONS[0]/'Models'/COLLECTIONS[1]/n) for n in UNI_NAMES]
        target=runtime/name
        save_json(target,cfg)
        paths[stage]=str(target)
    settings={'source_commit':'eff23d0a599e345fbdbfe85eca5595863b2d1192','image_root':str(image_root),
              'base_checkpoint':str(weight),'output_root':str(output),'configs':paths,
              'collections':COLLECTIONS,'workers':args.workers,
              'protocol':'official published-code config: 448, batch8, SGD, CosineWithWarmup, original loss weights and detach',
              'full_training_status':'not_started'}
    save_json(SETTINGS,settings)
    print(json.dumps(settings,ensure_ascii=True),flush=True)


def load_settings():
    if not SETTINGS.exists():raise RuntimeError('Run configure first')
    settings=json.loads(SETTINGS.read_text())
    if not Path(settings['base_checkpoint']).is_file():raise FileNotFoundError(settings['base_checkpoint'])
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    return settings


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def device_arg(value):
    import torch
    if value=='cpu':return ['cpu']
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Use CPU for preflight or the configured CUDA environment on the 3090 host.')
    return [int(x) for x in value.split(',')]


def preflight(args):
    import torch
    from data import build_dataloader
    from nets import build_model
    settings=load_settings();seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device=device_arg(args.device)
    if len(device)>1:raise ValueError('Use one device for measured preflight')
    cfg=json.loads(Path(settings['configs'][args.model]).read_text())
    tp=copy.deepcopy(cfg['training_params'])
    image_size=cfg['augmentation_params'][0]['size_h']
    tp.update({'batch_size':args.batch_size,'num_workers':0})
    tp['inter_val']=int(1168/cfg['training_params']['batch_size'])+1
    out=ROOT/'reproduction/preflight'/f'{args.model}_{args.device.replace(",","_")}_{time.time_ns()}'
    out.mkdir(parents=True)
    if args.model=='fusion':
        # Explicit diagnostic initializations, never under the formal out/ tree.
        diagnostic=out/'UNTRAINED_TASK_INITIALIZATIONS'
        for i,stage in enumerate(['cfp','oct']):
            uni=json.loads(Path(settings['configs'][stage]).read_text())
            branch=build_model(uni['training_params']['net'],uni['training_params'],False,'mmc',0)
            target=diagnostic/stage/'runs_0/best_model.pkl';target.parent.mkdir(parents=True)
            branch.save_model(str(target))
            del branch;gc.collect()
        tp['model_params']['pretrained_ckpts']=[str(diagnostic/s) for s in ['cfp','oct']]
        save_json(diagnostic/'NOT_FORMAL_MOR_TRAINING.json',{'warning':'Foundation-pretrained but untrained task adapters/heads. Only used to verify full EI assembly/inference. Never used as formal training initialization.'})
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],COLLECTIONS[0],cfg['paths']['mapping_path'],train=True)
    names,xs,ys=next(iter(loader))
    training=args.mode=='train'
    started=time.monotonic()
    processor=build_model(tp['net'],tp,training,'mmc',0)
    if args.precision=='bf16':
        if args.device=='cpu':raise ValueError('bf16 preflight is reserved for the CUDA experiment')
        from accelerate import Accelerator
        accelerator=Accelerator(mixed_precision='bf16')
        if training:
            processor.model,processor.opt.optim=accelerator.prepare(processor.model,processor.opt.optim)
        else:
            processor.model=accelerator.prepare_model(processor.model)
        processor.accelerator=accelerator
    processor.set_device(device)
    processor.set_mode('train' if training else 'eval')
    trainable={n:p.detach().clone() for n,p in processor.model.named_parameters() if p.requires_grad} if training else {}
    records=[]
    if args.device!='cpu':torch.cuda.reset_peak_memory_stats()
    print(json.dumps({'phase':'preflight_built','model':args.model,'mode':args.mode,'size':image_size,'base_pretrained':True,'input':{str(k):list(v.shape) for k,v in xs.items()}},ensure_ascii=True),flush=True)
    for step in range(args.steps if training else 1):
        t=time.monotonic()
        if training:
            lr=processor.opt.get_lr()
            scores,loss=processor.fit(xs,ys,device)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            row={'step':step+1,'lr_used':lr,'loss':float(loss.detach()),'output_shape':list(scores.shape)}
        else:
            scores=processor.predict(xs,device)
            if not torch.isfinite(scores).all():raise RuntimeError('Nonfinite logits')
            row={'step':1,'output_shape':list(scores.shape),'finite':True,'logits':scores.detach().cpu().tolist()}
        row['seconds']=time.monotonic()-t
        records.append(row);print(json.dumps(row),flush=True)
    changed=0;none=0;bad=0
    if training:
        for n,p in processor.model.named_parameters():
            if not p.requires_grad:continue
            changed+=not torch.equal(trainable[n],p.detach())
            none+=p.grad is None
            bad+=p.grad is not None and not bool(torch.isfinite(p.grad).all())
        if args.steps>=2 and changed==0:raise RuntimeError('No trainable parameter changed beyond warmup-zero step')
        if bad:raise RuntimeError('Nonfinite gradients')
    result={'status':'passed','model':args.model,'mode':args.mode,'device':args.device,'precision':args.precision,'resolution':image_size,
            'base_pretrained':True,'task_mor_pretrained':False,'diagnostic_only':True,
            'batch_size':args.batch_size,'labels':ys.tolist(),'sample_keys':list(names),'records':records,
            'gradient_tested':training,
            'changed_parameter_tensors':int(changed) if training else None,
            'trainable_grad_none':int(none) if training else None,
            'nonfinite_grad_tensors':int(bad) if training else None,
            'elapsed_seconds':time.monotonic()-started,'peak_cuda_bytes':torch.cuda.max_memory_allocated() if args.device!='cpu' else None}
    save_json(out/'result.json',result)
    save_json(ROOT/'reproduction'/f'latest_preflight_{args.model}.json',{'result_path':str(out/'result.json'),**result})
    print(json.dumps({'phase':'completed','result_path':str(out/'result.json'),'result':result},ensure_ascii=True),flush=True)


def train_one(settings,stage,device,run_id,seed):
    import torch
    from trainer import Trainer
    device_arg(device)
    cfg_path=Path(settings['configs'][stage]);cfg=json.loads(cfg_path.read_text())
    expected=Path(settings['output_root'])/COLLECTIONS[0]/'Models'/COLLECTIONS[1]/cfg_path.name/f'runs_{run_id}'
    completed=ROOT/'reproduction/completed'/f'{stage}_run{run_id}.json'
    if completed.exists() and (expected/'best_model.pkl').exists():
        print(f'Skipping completed {stage} run {run_id}',flush=True);return
    if expected.exists():raise RuntimeError(f'Partial output exists: {expected}. Resume is not implemented by the upstream Trainer; inspect before any restart.')
    for previous in range(run_id):
        if not (expected.parent/f'runs_{previous}'/'best_model.pkl').exists():
            raise RuntimeError('Run IDs must be prepared consecutively to preserve upstream modulo-3 initialization')
    if stage=='fusion':
        for base in cfg['training_params']['model_params']['pretrained_ckpts']:
            ckpt=Path(base)/f'runs_{run_id%3}'/'best_model.pkl'
            if not ckpt.is_file():raise FileNotFoundError(f'Missing actual MoR training checkpoint: {ckpt}')
    seed_all(seed)
    paths=cfg['paths'];paths.update({'train_collection':COLLECTIONS[0],'val_collection':COLLECTIONS[1],'config_path':str(cfg_path)})
    receipt={'stage':stage,'seed':seed,'run_id':run_id,'config':str(cfg_path),'device':device,'state':'training',
             'precision':os.environ.get('ACCELERATE_MIXED_PRECISION','no') if device=='-1' else 'fp32',
             'attention_backend':'native_sdpa' if os.environ.get('EI_USE_SDPA')=='1' else 'upstream'}
    save_json(ROOT/'reproduction/current_training.json',receipt)
    trainer=Trainer(paths,cfg['training_params'],cfg['augmentation_params'],device)
    if trainer.run_num!=run_id:raise RuntimeError('Unexpected upstream run assignment')
    trainer.train()
    ckpt=Path(trainer.out)/'best_model.pkl'
    if not ckpt.is_file():raise RuntimeError('Training ended without best_model.pkl')
    receipt.update({'state':'completed','best_validation_mAP':float(trainer.metric),'checkpoint':str(ckpt),'iterations':trainer.iteration})
    save_json(completed,receipt);save_json(ROOT/'reproduction/current_training.json',receipt)
    status_path=ROOT/'reproduction/run_status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    status.setdefault('completed_formal_stages',{})[f'{stage}_run{run_id}']=receipt
    status['formal_mor_training']='partial_or_completed' if stage in ['cfp','oct'] else status.get('formal_mor_training')
    if stage=='fusion':status['formal_fusion_training']='completed_at_least_one_run'
    save_json(status_path,status)
    del trainer;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()


def test_once(args):
    settings=load_settings();device_arg(args.device)
    from predict import main as predict_main
    from evaluate import main as evaluate_main
    marker=ROOT/'reproduction/completed'/f'fusion_test_run{args.run_id}.json'
    if marker.exists():raise RuntimeError(f'Test already recorded in {marker}; avoid repeated test-set tuning.')
    if not (ROOT/'reproduction/completed'/f'fusion_run{args.run_id}.json').exists():raise RuntimeError('Complete formal fusion training before final test')
    train,val,test=COLLECTIONS;cfg=settings['configs']['fusion']
    predict_main(train,val,cfg,test,args.run_id,args.device)
    evaluate_main(train,val,cfg,test,args.run_id)
    save_json(marker,{'state':'completed','run_id':args.run_id,'config':cfg,'official_probability_and_rounding_protocol':True})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('configure')
    p.add_argument('--image-root',required=True);p.add_argument('--base-checkpoint',default=str(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth'))
    p.add_argument('--output-root',default=str(ROOT/'out'));p.add_argument('--workers',type=int,default=8)
    p=sub.add_parser('preflight');p.add_argument('--model',choices=['cfp','oct','fusion'],required=True)
    p.add_argument('--mode',choices=['train','inference'],default='train');p.add_argument('--device',default='cpu')
    p.add_argument('--steps',type=int,default=2);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--seed',type=int,default=0);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--precision',choices=['fp32','bf16'],default='fp32')
    p=sub.add_parser('train');p.add_argument('--model',choices=['cfp','oct','fusion'],required=True)
    p.add_argument('--device',default='0');p.add_argument('--run-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
    p=sub.add_parser('all');p.add_argument('--device',default='0');p.add_argument('--runs',type=int,default=3)
    p=sub.add_parser('test');p.add_argument('--device',default='0');p.add_argument('--run-id',type=int,default=0)
    args=parser.parse_args()
    if args.command=='configure':configure(args)
    elif args.command=='preflight':preflight(args)
    elif args.command=='train':train_one(load_settings(),args.model,args.device,args.run_id,args.seed)
    elif args.command=='all':
        settings=load_settings()
        if args.runs not in [1,2,3]:raise ValueError('Official modulo-3 initialization supports 1 to 3 aligned runs')
        for run in range(args.runs):
            for stage in ['cfp','oct','fusion']:train_one(settings,stage,args.device,run,run)
    elif args.command=='test':test_once(args)

if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
