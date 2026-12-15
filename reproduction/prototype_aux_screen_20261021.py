"""Paired finite-budget original-path prototype auxiliary repair. No Test/retry."""
import argparse,copy,gc,hashlib,json,os,sys,traceback,types
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reproduction.branch_diagnostic_20261019 import read,save,sha,now,measure
from reproduction.prototype_aux_20261021 import (PrototypeAux,attach_aux,processor_class,
                                                build_processor,write_delta,cpu_unit)
OUT=ROOT/'reproduction/prototype_aux_repair_20261021'
LIMIT=1470
OWNED=None


def mutable(n):return n.startswith(('smsa_adapters.','prototype_aux.'))


def context():
    import torch
    from reproduce import seed_all
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings=read(ROOT/'reproduction/settings.json');cfg=read(settings['configs']['fusion'])
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    cfg['training_params']['lr']=.0001
    cfg['training_params']['schedule_params']=dict(cfg['training_params']['schedule_params'],
        warmup_epochs=1,total_epochs=10,eta_min=1e-7)
    p=cfg['training_params']
    assert p['batch_size']==8 and p['route_sup_loss_weight']==.1 and p['score_sup']
    assert p['prior_gaps']==[1,.001] and p['second_single_loss_weight']==1
    assert settings['collections'][:2]==['mmc-amd_train_balance','mmc-amd_val']
    protocol=read(OUT/'protocol.json');assert protocol['updates_each_arm']==LIMIT
    ref=read(OUT/'baseline_msra_reference.json')
    files={str(ROOT/f):sha(ROOT/f) for f in ['trainer.py','predictor.py','data/dataset.py','data/augmentation.py',
        'data/dataloader.py','nets/ei_fusion.py','nets/processor.py','nets/optimizer.py',
        'reproduction/prototype_aux_20261021.py','reproduction/prototype_aux_screen_20261021.py',
        'reproduction/ccf_residual_20261021.py','reproduction/smsa_patch_adapter.py',
        'reproduction/shared_gate_control_20261019.py','reproduction/branch_diagnostic_20261019.py']}
    files.update(read(ROOT/'reproduction/shared_gate_20261019/seed0/initialization.json')['same_seed_task_weights_and_config'])
    for p in [OUT/'protocol.json',OUT/'baseline_msra_reference.json',ROOT/'reproduction/settings.json',Path(settings['configs']['fusion'])]:files[str(p)]=sha(p)
    files[ref['checkpoint']]=ref['checkpoint_sha256'];files[ref['validation_npz']]=ref['validation_npz_sha256']
    init_path=OUT/'initialize/auxiliary_initialization.pt'
    if init_path.exists():files[str(init_path)]=sha(init_path)
    for p,h in files.items():assert sha(p)==h,p
    seed_all(0)
    return settings,cfg,ref,files


def base_model(cfg,ref):
    from nets import build_model
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    return load_msra_baseline(build_model(cfg['training_params']['net'],cfg['training_params'],False,'mmc',0).model,ref)


def initialize():
    global OWNED
    import torch
    from data import build_dataloader
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest=OUT/'initialize';dest.mkdir();OWNED=dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid()})
    settings,cfg,ref,files=context()
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
    unique={row[0]:row for row in loader.dataset.lst};loader.dataset.lst=list(unique.values())
    assert len(unique)==610
    # All original train views, plus the validation views, are hashed; Test untouched.
    image_paths=set()
    for split in ['mmc-amd_train_balance','mmc-amd_val']:
        for line in (Path(cfg['paths']['collection_root'])/split/'anno.txt').read_text().splitlines():
            for part in line.split('\t')[0].split(','):
                for image in part.split(' '):image_paths.add(str(Path(cfg['paths']['image_root'])/image))
    save(dest/'image_manifest.json',{p:sha(p) for p in sorted(image_paths)})
    model=base_model(cfg,ref);base_hash=tensor_hash(model.state_dict().items());model.cuda().eval()
    captured={}
    def hook(m):
        def capture(module,args):captured[m]=args[0].detach().float().cpu()
        return capture
    handles=[model.second_backbones[m].fc.register_forward_pre_hook(hook(m)) for m in ['0','1']]
    features={m:[] for m in ['0','1']};labels=[];ids=[]
    for step,(names,xs,y) in enumerate(loader):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):model({m:v.float().cuda() for m,v in xs.items()})
        for m in features:features[m].append(captured[m])
        labels.extend(y.tolist());ids.extend(names)
        if step%10==0:print(json.dumps({'stage':'train_only_prototype_initialization','cases':len(ids),'total':610,'time':now()}),flush=True)
    for h in handles:h.remove()
    assert tensor_hash(model.state_dict().items())==base_hash
    features={m:torch.cat(v) for m,v in features.items()};y=torch.tensor(labels)
    aux=PrototypeAux()
    with torch.no_grad():
        z=aux.embeddings(features)
        # Every class contributes one mean per modality, independent of class size.
        for c in range(4):
            center=sum(z[m][y==c].mean(0) for m in ['0','1'])/2
            aux.prototypes[c].copy_(torch.nn.functional.normalize(center,dim=0))
    torch.save({'auxiliary_state_dict':aux.state_dict(),'base_parameter_sha256':base_hash,
        'class_support':torch.bincount(y,minlength=4).tolist(),'training_only':True,
        'same_init_for_both_arms':True},dest/'auxiliary_initialization.pt')
    torch.save({'features':features,'labels':y,'ids':ids},dest/'train_CLS_for_audit.pt')
    save(dest/'passed.json',{'state':'passed','time':now(),'base_parameter_sha256':base_hash,
         'source_input_sha256':files,'new_parameters':98560,'class_support':torch.bincount(y,minlength=4).tolist(),
         'init_sha256':sha(dest/'auxiliary_initialization.pt'),'training_only':True,
         'balanced_class_mean_initialization':True,'no_Test':True})
    os.sync()


def preflight():
    global OWNED
    import torch
    from data import build_dataloader
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest=OUT/'preflight';dest.mkdir();OWNED=dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid()})
    settings,cfg,ref,files=context();unit=cpu_unit()
    init=torch.load(OUT/'initialize/auxiliary_initialization.pt',map_location='cpu',weights_only=True)
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0;tp['inter_val']=147
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train',cfg['paths']['mapping_path'],False)
    rows=[loader.dataset[next(i for i,row in enumerate(loader.dataset.lst) if row[1]==c)] for c in ['no_amd','dry_amd','pcv','wet_amd']]
    xs={m:torch.from_numpy(np.stack([r[1][m] for r in rows])).float().cuda() for m in [0,1]}
    y=torch.tensor([r[2] for r in rows]).cuda();arms={};initial_score=None
    for arm in ['control','prototype']:
        proc=build_processor(ref,init,arm,model_name=tp['net'],training_params=tp,training=True,dataset_type='mmc',run_num=0)
        raw=proc.model;raw.cuda().train();raw._prototype_step=147
        assert {id(p) for g in proc.opt.optim.param_groups for p in g['params']}=={id(p) for p in raw.parameters() if p.requires_grad}
        frozen_hash=tensor_hash((n,v) for n,v in raw.state_dict().items() if not mutable(n))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):score=raw(xs)[0].detach().clone()
        if initial_score is None:initial_score=score
        else:assert torch.equal(score,initial_score)
        initial_aux=tensor_hash(raw.prototype_aux.state_dict().items())
        components=[]
        for step in range(1,9):
            raw._prototype_step=147 if step==1 else step
            with torch.autocast('cuda',dtype=torch.bfloat16):s,loss=proc.fit(dict(xs),y,device=['cuda:0'])
            assert torch.isfinite(loss)
            if step==1:
                components.append(proc.last_components)
                if arm=='prototype':
                    assert all(z['prototype_norm']>0 for z in proc.last_components['gradient_probes'])
            assert all(p.grad is None for n,p in raw.named_parameters() if not mutable(n))
        if arm=='control':assert tensor_hash(raw.prototype_aux.state_dict().items())==initial_aux
        else:assert tensor_hash(raw.prototype_aux.state_dict().items())!=initial_aux
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        xs8={m:v.repeat(2,1,1,1,1) for m,v in xs.items()};raw._prototype_step=147
        with torch.autocast('cuda',dtype=torch.bfloat16):s,loss=proc.fit(xs8,y.repeat(2),device=['cuda:0'])
        assert torch.isfinite(loss)
        assert tensor_hash((n,v) for n,v in raw.state_dict().items() if not mutable(n))==frozen_hash
        arms[arm]={'state':'passed','frozen_EI_state_sha256':frozen_hash,'four_case_steps':8,
            'batch8_reserved_bytes':torch.cuda.max_memory_reserved(),'initial_outputs_identical':True,
            'first_gradient_components':components[0],'optimizer_parameters':sum(p.numel() for p in raw.parameters() if p.requires_grad)}
        del proc,raw,s,loss,xs8;gc.collect();torch.cuda.empty_cache()
    assert arms['control']['frozen_EI_state_sha256']==arms['prototype']['frozen_EI_state_sha256']
    probes=arms['prototype']['first_gradient_components']['gradient_probes']
    calibrated=max(1e-6,min(.05,min(.1*z['original_norm']/(z['prototype_norm']+1e-30) for z in probes)))
    assert all(sha(p)==h for p,h in files.items())
    save(dest/'passed.json',{'state':'passed','time':now(),'unit':unit,'arms':arms,'source_input_sha256':files,
        'old_classifier_and_route_preserved':True,'prototype_gradient_to_MSRA_verified':True,
        'preflight_state_not_reused':True,'no_Test':True,'calibrated_lambda':calibrated,
        'calibration_rule':'training-only initial4-case up-gradient ratio target10percent, cap0.05 floor1e-6; no validation tuning'})
    os.sync()


class TracedLoader:
    def __init__(self,loader,active):self.loader=loader;self.active=active
    def __getattr__(self,n):return getattr(self.loader,n)
    def __iter__(self):
        for batch in self.loader:
            self.active['ids']=list(batch[0]);yield batch


def input_digest(xs,full=False):
    h=hashlib.sha256()
    for k,x in sorted(xs.items()):
        a=x.detach().cpu().contiguous().numpy()
        h.update(str(k).encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode())
        h.update(a.tobytes() if full else a.reshape(-1)[::4096].tobytes())
    return h.hexdigest()


def train(arm):
    global OWNED
    import torch,trainer as upstream
    from reproduction.shared_gate_control_20261019 import tensor_hash
    settings,cfg,ref,files=context()
    pre=read(OUT/'preflight/passed.json');assert pre['state']=='passed' and files==pre['source_input_sha256']
    assert read(OUT/'formal_launch_review.json')['state']=='passed'
    dest=OUT/arm;dest.mkdir();OWNED=dest
    save(dest/'started.json',{'time':now(),'pid':os.getpid(),'arm':arm,'max_updates':LIMIT,'seed':0,'no_Test':True})
    init=torch.load(OUT/'initialize/auxiliary_initialization.pt',map_location='cpu',weights_only=True)
    init['prototype_lambda']=pre['calibrated_lambda']
    cfg['paths']['output_root']=str(OUT/'outputs'/arm)
    cfgpath=dest/f'fusion_seed0_proto_{arm}.json';save(cfgpath,cfg)
    paths=copy.deepcopy(cfg['paths']);paths.update(train_collection=settings['collections'][0],val_collection=settings['collections'][1],config_path=str(cfgpath))
    active={};capture={};initial={};log=(dest/'training_components.jsonl').open('x')
    def build(**kw):
        proc=build_processor(ref,init,arm,**kw);raw=proc.model
        initial.update(frozen_sha256=tensor_hash((n,v) for n,v in raw.state_dict().items() if not mutable(n)),
             MSRA_sha256=tensor_hash(raw.smsa_adapters.state_dict().items()),aux_sha256=tensor_hash(raw.prototype_aux.state_dict().items()))
        assert initial['frozen_sha256']==pre['arms'][arm]['frozen_EI_state_sha256']
        def small_save(self,path):
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            write_delta(Path(path).with_name('best_delta.pt'),raw,ref,active['trainer'].iteration)
        proc.save_model=types.MethodType(small_save,proc)
        old_fit=proc.fit
        def logged(self,xs,ys,device,**kw):
            step=active['trainer'].iteration
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            raw._prototype_step=step
            source={'ids':active['ids'],'labels':ys.cpu().tolist(),'sampled_input_sha256':input_digest(xs)}
            if step==1 or step%147==0:source['full_input_sha256']=input_digest(xs,True)
            result=old_fit(xs,ys,device,**kw)
            row={'time':now(),'iteration':step,**source,**self.last_components,'lr_after_step':float(self.opt.get_lr())}
            log.write(json.dumps(row)+'\n')
            if step%20==0:
                log.flush();save(dest/f'status_step{step:04d}.json',{'time':now(),'iteration':step,'arm':arm,'loss':row['total_loss'],'prototype_loss':row['prototype_loss']})
            return result
        proc.fit=types.MethodType(logged,proc)
        return proc
    old_predict=upstream.Predictor.predict
    def predict(self,device):
        r=old_predict(self,device);capture['validation']=r;return r
    upstream.build_model=build;upstream.Predictor.predict=predict
    class BoundedTrainer(upstream.Trainer):
        def validate(self):
            super().validate()
            ids,scores,y=capture.pop('validation');baseline=np.load(ref['validation_npz'],allow_pickle=False)
            assert np.array_equal(np.array(ids),baseline['ids']) and np.array_equal(y,baseline['labels'])
            if self.iteration==0:assert np.array_equal(scores,baseline['scores'])
            row={'iteration':self.iteration,'time':now(),'metrics':measure(scores,y),'original_mAP_best':float(self.metric)}
            save(dest/f'validation_step{self.iteration:04d}.json',row)
            np.savez_compressed(dest/f'validation_step{self.iteration:04d}.npz',ids=np.array(ids),labels=y,scores=scores)
            print(json.dumps({'arm':arm,'validation':row}),flush=True)
            if self.iteration>=LIMIT:self.end=True
    t=BoundedTrainer(paths,copy.deepcopy(cfg['training_params']),cfg['augmentation_params'],'-1');active['trainer']=t
    assert t.inter_val==147 and t.run_num==0 and t.accelerator.mixed_precision=='bf16'
    t.train_loader=TracedLoader(t.train_loader,active)
    save(dest/'initialization.json',{'time':now(),**initial,'source_input_sha256':files,
         'base_checkpoint_sha256':ref['checkpoint_sha256'],'original_Trainer_and_Accelerate':True,
         'same_MSRA_and_auxiliary_initialization':True,'train_rows':1168,'validation_cases':79,
         'trainable_parameters':pre['arms'][arm]['optimizer_parameters'],'original_prediction_path_preserved':True})
    t.train();log.close()
    raw=t.accelerator.unwrap_model(t.model.model)
    assert t.iteration==LIMIT
    assert tensor_hash((n,v) for n,v in raw.state_dict().items() if not mutable(n))==initial['frozen_sha256']
    assert tensor_hash(raw.smsa_adapters.state_dict().items())!=initial['MSRA_sha256']
    aux_changed=tensor_hash(raw.prototype_aux.state_dict().items())!=initial['aux_sha256']
    assert aux_changed==(arm=='prototype')
    assert all(sha(p)==h for p,h in files.items())
    image_manifest=read(OUT/'initialize/image_manifest.json');assert all(sha(p)==h for p,h in image_manifest.items())
    final=Path(t.out)/'final_delta.pt';write_delta(final,raw,ref,t.iteration)
    cp=Path(t.out)/'best_delta.pt';state=torch.load(cp,map_location='cpu',weights_only=True)
    base=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    reconstructed=dict(base)
    reconstructed.update({'smsa_adapters.'+k:v for k,v in state['MSRA_state_dict'].items()})
    reconstructed.update({'prototype_aux.'+k:v for k,v in state['auxiliary_state_dict'].items()})
    assert tensor_hash(reconstructed.items())==state['full_model_state_sha256']
    validations=[read(p) for p in sorted(dest.glob('validation_step*.json'))]
    best=max(validations,key=lambda x:x['metrics']['mAP']);assert best['iteration']==state['iteration'] and abs(best['metrics']['mAP']-t.metric)<1e-10
    trace=[json.loads(x) for x in (dest/'training_components.jsonl').read_text().splitlines()]
    assert len(trace)==LIMIT and abs(trace[-1]['lr_after_step']-1e-7)<1e-12
    assert all(abs(x['lambda']-(pre['calibrated_lambda']*min(x['iteration']/147,1) if arm=='prototype' else 0))<1e-12 for x in trace)
    complete={'state':'completed','time':now(),'arm':arm,'iterations':t.iteration,'best_by_raw_mAP':best,'final':validations[-1],
         'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'final_delta':str(final),'final_delta_sha256':sha(final),
         'frozen_original_EI_state_unchanged':True,'MSRA_parameters_changed':True,'auxiliary_parameters_changed':aux_changed,
         'source_and_images_unchanged':True,'full_delta_reconstruction_verified':True,'all79_step0_scores_exact':True,
         'prototype_lambda':pre['calibrated_lambda'],
         'baseline':ref['validation_metrics'],'accepted_vs_start':bool(best['metrics']['mAP']>ref['validation_metrics']['mAP']+1e-10 and best['metrics']['mS2']>=ref['validation_metrics']['mS2']-1e-10),
         'no_Test':True,'server_remains_on':True,'scope':'same selected MSRA start and1470 extra updates per arm, not cold-start full factorial reproduction'}
    save(dest/'completed.json',complete);os.sync();print(json.dumps(complete),flush=True)


def compare():
    global OWNED
    dest=OUT/'comparison';dest.mkdir();OWNED=dest
    c=read(OUT/'control/completed.json');p=read(OUT/'prototype/completed.json')
    assert c['state']==p['state']=='completed' and c['iterations']==p['iterations']==LIMIT
    ct=[json.loads(x) for x in (OUT/'control/training_components.jsonl').read_text().splitlines()]
    pt=[json.loads(x) for x in (OUT/'prototype/training_components.jsonl').read_text().splitlines()]
    for a,b in zip(ct,pt):
        for k in ['iteration','ids','labels','sampled_input_sha256','full_input_sha256']:
            assert a.get(k)==b.get(k),(a['iteration'],k)
    paired=[]
    for step in range(0,LIMIT+1,147):
        a=read(OUT/f'control/validation_step{step:04d}.json');b=read(OUT/f'prototype/validation_step{step:04d}.json')
        paired.append({'iteration':step,'control':a['metrics'],'prototype':b['metrics'],
            'difference_pp':{k:100*(b['metrics'][k]-a['metrics'][k]) for k in ['mAP','mAUC','mS2']}})
    step=p['best_by_raw_mAP']['iteration'];same=paired[step//147]
    best_comp=c['best_by_raw_mAP']['metrics'];best_proto=p['best_by_raw_mAP']['metrics']
    result={'state':'completed','time':now(),'control':c,'prototype':p,'paired_same_steps':paired,
        'case_order_and_sampled_inputs_match_all1470_steps':True,'full_augmented_inputs_match_at11_probe_steps':True,
        'candidate_best_compared_with_same_step_control':same,
        'best_vs_best_difference_pp':{k:100*(best_proto[k]-best_comp[k]) for k in ['mAP','mAUC','mS2']},
        'accepted_vs_start':p['accepted_vs_start'],
        'additional_prototype_effect_supported':bool(p['accepted_vs_start'] and best_proto['mAP']>best_comp['mAP']+1e-10 and best_proto['mS2']>=best_comp['mS2']-1e-10),
        'no_Test':True,'no_more_training_or_parameter_search':True,'server_remains_on':True}
    save(dest/'completed.json',result);os.sync();print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['initialize','preflight','control','prototype','compare'])
    phase=parser.parse_args().phase
    try:
        train(phase) if phase in ['control','prototype'] else globals()[phase]()
    except Exception:
        if OWNED is not None and not (OWNED/'failed.json').exists():
            save(OWNED/'failed.json',{'time':now(),'pid':os.getpid(),'traceback':traceback.format_exc(),'automatic_retry':False})
        raise
