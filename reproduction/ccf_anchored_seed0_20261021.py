"""One anchored CCF repair screen: fresh CCF, frozen EI+MSRA, no Test/restarts."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import traceback
import types
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction.branch_diagnostic_20261019 import read, sha, save, now, measure
from reproduction.ccf_anchored_repair_20261021 import (attach_anchored_ccf, load_msra_baseline,
        repair_build_model, write_delta, unit, anchor_kl, processor_type)
OUT = ROOT / 'reproduction/innovation_seed0_ccf_anchored_repair_20261021'
LIMIT = 1470
OWNS_PHASE = False


def context():
    import torch
    from reproduce import seed_all
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings = read(ROOT / 'reproduction/settings.json')
    cfg = read(settings['configs']['fusion'])
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    assert settings['collections'][:2] == ['mmc-amd_train_balance', 'mmc-amd_val']
    p = cfg['training_params']
    p['lr'] = .0001
    p['schedule_params'] = dict(p['schedule_params'], total_epochs=10, warmup_epochs=1, eta_min=1e-7)
    p['ccf_anchor_lambda'] = 1.0
    p['ccf_anchor_temperature'] = 1.0
    protocol = read(OUT / 'repair_protocol.json')
    assert protocol['status'] == 'authorized_fixed_protocol'
    assert protocol['lambda_KL'] == 1.0 and protocol['lr'] == .0001
    assert protocol['total_steps'] == LIMIT and protocol['max_updates'] == LIMIT
    assert p['batch_size'] == 8 and p['lr_schedule'] == 'CosineWithWarmup'
    assert p['route_sup_loss_weight'] == .1 and p.get('route_loss_impl', 'nll') == 'nll'
    assert p['prior_gaps'] == [1, .001] and p['first_single_loss_weight'] == .3
    assert p['score_sup'] and p['mm_loss_weight'] == 1 and p['second_single_loss_weight'] == 1
    init = read(ROOT / 'reproduction/shared_gate_20261019/seed0/initialization.json')
    files = dict(init['same_seed_task_weights_and_config'])
    files.update({str(ROOT / k): v for k, v in init['source_sha256'].items()})
    for f in ['trainer.py', 'predictor.py', 'reproduction/smsa_patch_adapter.py',
              'reproduction/ccf_residual_20261021.py', 'reproduction/ccf_anchored_repair_20261021.py',
              'reproduction/ccf_anchored_seed0_20261021.py',
              'reproduction/branch_diagnostic_20261019.py']:
        files[str(ROOT / f)] = sha(ROOT / f)
    files[str(OUT / 'repair_protocol.json')] = sha(OUT / 'repair_protocol.json')
    reference_path = OUT / 'baseline_msra_reference.json'
    reference = read(reference_path)
    files[str(reference_path)] = sha(reference_path)
    files[reference['checkpoint']] = reference['checkpoint_sha256']
    files[reference['validation_npz']] = reference['validation_npz_sha256']
    for path, digest in files.items():
        assert sha(path) == digest, path
    seed_all(0)
    return settings, cfg, files, reference


def preflight():
    global OWNS_PHASE
    import torch
    import torch.nn.functional as F
    from data import build_dataloader
    from nets import build_model
    from reproduction.shared_gate_control_20261019 import tensor_hash
    dest = OUT / 'preflight'
    if dest.exists():
        raise RuntimeError('Preflight already exists; preserve attempt evidence')
    dest.mkdir(parents=True)
    OWNS_PHASE = True
    save(dest / 'started.json', {'time': now(), 'pid': os.getpid()})
    settings, cfg, files, ref = context()
    unit_result = unit()
    tp = copy.deepcopy(cfg['training_params']); tp['num_workers'] = 0
    loader = build_dataloader(cfg['paths'], tp, cfg['augmentation_params'], 'mmc-amd_train',
                              cfg['paths']['mapping_path'], False)
    names = ['no_amd', 'dry_amd', 'pcv', 'wet_amd']
    picks = [next(i for i, row in enumerate(loader.dataset.lst) if row[1] == c) for c in names]
    rows = [loader.dataset[i] for i in picks]
    xs = {k: torch.from_numpy(np.stack([r[1][k] for r in rows])).float().to('cuda:0') for k in [0, 1]}
    y = torch.tensor([r[2] for r in rows], device='cuda:0')
    assert y.tolist() == [0, 1, 2, 3]
    proc = build_model(tp['net'], tp, False, 'mmc', 0)
    model = load_msra_baseline(proc.model, ref)
    original_hash = tensor_hash(model.state_dict().items())
    cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    attach_anchored_ccf(model)
    assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert tensor_hash((n,p) for n,p in model.state_dict().items() if not n.startswith('ccf.')) == original_hash
    model.to('cuda:0').train()
    def forward(inputs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(inputs)
    model._ccf_enabled = False
    with torch.no_grad():
        original = forward(xs)
    model._ccf_enabled = True
    with torch.no_grad():
        adapted = forward(xs)
    assert all(torch.equal(original[i], adapted[i]) for i in [0, 3])
    assert all(torch.equal(original[i][k], adapted[i][k]) for i in [1, 2] for k in [0, 1])
    assert all(not child.training for n,child in model.named_children() if n != 'ccf')
    cls_shapes = {k: list(v.shape) for k,v in model._ccf_features.items()}
    assert all(shape == [4,768] for shape in cls_shapes.values())
    del original, adapted
    opt = torch.optim.SGD(model.ccf.parameters(), lr=.0001, momentum=.95, weight_decay=0)
    trace, probes = [], []
    for step in range(1, 33):
        opt.zero_grad(set_to_none=True)
        score = forward(xs)[0]
        ce = F.cross_entropy(score.float(), y)
        kl = anchor_kl(score, model._anchor_base_logits)
        if step == 1: assert abs(float(kl.detach())) < 1e-6
        loss = ce + kl
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.ccf.parameters())
        assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('ccf.'))
        if step in [1,2]:
            norms = {n: float(p.grad.norm()) for n,p in model.ccf.named_parameters()}
            assert norms['head.weight'] > 0
            if step == 2:
                assert all(v > 0 for v in norms.values())
            probes.append({'step': step, 'norms': norms})
        opt.step()
        if step in [1, 20, 32]:
            row = {'step':step, 'CE':float(ce.detach()), 'KL':float(kl.detach()), 'accuracy':float((score.argmax(1)==y).float().mean())}
            trace.append(row); save(dest/f'status_step{step:04d}.json', row)
            print(json.dumps(row), flush=True)
        del score, loss, ce, kl
    opt.zero_grad(set_to_none=True)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    xs8 = {k:v.repeat(2,1,1,1,1) for k,v in xs.items()}
    # Exercise the actual unmodified EI loss/optimizer entry point as well.
    tp['inter_val'] = 147
    full_proc = processor_type()(model, tp, True)
    for group in full_proc.opt.optim.param_groups:
        group['params'] = [p for p in group['params'] if p.requires_grad]
    assert {id(p) for g in full_proc.opt.optim.param_groups for p in g['params']} == {id(p) for p in model.ccf.parameters()}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        score, loss = full_proc.fit(xs8, y.repeat(2), device=['cuda:0'])
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.ccf.parameters())
    memory = {'batch':8, 'allocated':torch.cuda.max_memory_allocated(),
              'reserved':torch.cuda.max_memory_reserved(), 'total':torch.cuda.get_device_properties(0).total_memory,
              'repeated_four_real_training_cases':True}
    memory['original_ProcessorEI_fit_and_optimizer_passed'] = True
    memory['anchored_backward_and_loss_logging_passed'] = True
    memory['loss_components'] = full_proc.last_anchor_components
    assert abs(memory['loss_components']['total_loss_with_anchor'] - float(loss.detach())) < 1e-5
    assert tensor_hash((n,p) for n,p in model.state_dict().items() if not n.startswith('ccf.')) == original_hash
    assert all(sha(p)==h for p,h in files.items())
    save(dest/'passed.json', {'state':'passed','time':now(), 'unit':unit_result,
         'initial_baseline_sha256':original_hash, 'new_parameters':197120,
         'cpu_and_cuda_rng_preserved_on_attach':True,'initial_all_outputs_exact':True,
         'frozen_state_unchanged':True,'frozen_gradients_none':True,
         'case_level_cls_shapes':cls_shapes,'gradient_probes':probes, 'probe_steps':32,
         'scope':'32-step real-case KL/gradient/immutable-baseline probe; not a200-step overfit claim',
         'KL_direction_base_to_new':True,'lambda_KL':1.0,'temperature':1.0,
         'trace':trace,'batch8_memory_probe':memory,'source_input_sha256':files,
         'formal_initialization_not_updated':True,'no_test':True})


def train():
    global OWNS_PHASE
    import torch
    import trainer as upstream
    from reproduction.shared_gate_control_20261019 import tensor_hash
    settings,cfg,files,ref = context()
    pre = read(OUT/'preflight/passed.json'); assert pre['state']=='passed'
    assert all(sha(p)==h for p,h in pre['source_input_sha256'].items())
    dest=OUT/'screen'
    if dest.exists():
        raise RuntimeError('Existing screen; no restart/continuation')
    dest.mkdir(); OWNS_PHASE=True
    save(dest/'started.json',{'time':now(),'pid':os.getpid(),'seed':0,'max_updates':LIMIT,'test_evaluated':False})
    cfg_path=dest/'fusion_seed0_ccf_anchored.json'
    cfg['paths']['output_root']=str(OUT/'outputs'); save(cfg_path,cfg)
    paths=copy.deepcopy(cfg['paths'])
    paths.update(train_collection=settings['collections'][0],val_collection=settings['collections'][1],config_path=str(cfg_path))
    capture={}; init={}; active={}
    component_log=(dest/'training_components.jsonl').open('x')
    def build(**kw):
        processor=repair_build_model(ref,**kw); model=processor.model
        init.update(base_parameter_sha256=tensor_hash((n,p) for n,p in model.state_dict().items() if not n.startswith('ccf.')),
                    ccf_parameter_sha256=tensor_hash(model.ccf.state_dict().items()))
        assert init['base_parameter_sha256']==pre['initial_baseline_sha256']
        def save_small(self, path):
            raw=self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            write_delta(Path(path).with_name('best_ccf_delta.pt'), raw,ref,active['trainer'].iteration)
        processor.save_model=types.MethodType(save_small,processor)
        original_fit=processor.fit
        def logged_fit(self,*args,**kwargs):
            result=original_fit(*args,**kwargs)
            row={'iteration':active['trainer'].iteration, **self.last_anchor_components, 'lr_after_step':float(self.opt.get_lr())}
            component_log.write(json.dumps(row)+'\n')
            if row['iteration']%20==0:component_log.flush()
            return result
        processor.fit=types.MethodType(logged_fit,processor)
        return processor
    original_predict=upstream.Predictor.predict
    def predict(self,device):
        result=original_predict(self,device);capture['validation']=result;return result
    upstream.build_model=build;upstream.Predictor.predict=predict
    class ScreenTrainer(upstream.Trainer):
        def validate(self):
            super().validate()
            ids,scores,labels=capture.pop('validation')
            assert len(ids)==len(set(ids))==79
            baseline=np.load(ref['validation_npz'],allow_pickle=False)
            assert np.array_equal(np.array(ids),baseline['ids']) and np.array_equal(labels,baseline['labels'])
            metrics=measure(scores,labels)
            if self.iteration==0:
                assert np.array_equal(scores,baseline['scores']), 'Step0 must exactly reproduce selected MSRA validation scores'
                assert all(abs(metrics[k]-ref['validation_metrics'][k])<1e-10 for k in ['mAP','mAUC','mS2'])
            record={'iteration':self.iteration,'time':now(),'metrics':metrics,
                    'best_validation_mAP':float(self.metric),'no_improve':self.no_improve}
            save(dest/f'validation_step{self.iteration:04d}.json',record)
            np.savez_compressed(dest/f'validation_step{self.iteration:04d}.npz',ids=np.array(ids),labels=labels,scores=scores)
            print(json.dumps({'validation':record}),flush=True)
            if self.iteration>=LIMIT:self.end=True
    t=ScreenTrainer(paths,copy.deepcopy(cfg['training_params']),cfg['augmentation_params'],'-1')
    active['trainer']=t
    assert t.run_num==0 and t.inter_val==147 and t.accelerator.mixed_precision=='bf16'
    save(dest/'initialization.json',{**init,'new_parameters':197120,'source_input_sha256':files,
         'base_checkpoint':ref['checkpoint'],'base_checkpoint_sha256':ref['checkpoint_sha256'],
         'optimizer_covers_only_ccf':True,'old_EI_and_MSRA_frozen':True,'preflight_initial_state_matches':True,
         'original_Trainer_and_Accelerate':True,'train_rows':1168,'validation_cases':79})
    t.train()
    component_log.close()
    raw=t.accelerator.unwrap_model(t.model.model)
    components=[json.loads(line) for line in (dest/'training_components.jsonl').read_text().splitlines()]
    assert len(components)==t.iteration
    assert [v['iteration'] for v in components]==list(range(1,t.iteration+1))
    assert all(v['lambda_KL']==1.0 and v['KL_base_to_new']>=-1e-6 for v in components)
    assert abs(t.model.opt.get_lr()-1e-7)<1e-12 if t.iteration==LIMIT else True
    assert t.iteration<=LIMIT
    assert tensor_hash(raw.ccf.state_dict().items())!=init['ccf_parameter_sha256']
    assert tensor_hash((n,p) for n,p in raw.state_dict().items() if not n.startswith('ccf.'))==init['base_parameter_sha256']
    assert all(sha(p)==h for p,h in files.items())
    cp=Path(t.out)/'best_ccf_delta.pt';assert cp.exists()
    final=Path(t.out)/'final_ccf_delta.pt';write_delta(final,raw,ref,t.iteration)
    validations=[read(p) for p in sorted(dest.glob('validation_step*.json'))]
    best=max(validations,key=lambda v:v['metrics']['mAP'])
    assert abs(best['metrics']['mAP']-t.metric)<1e-10
    delta=torch.load(cp,map_location='cpu',weights_only=True)
    assert delta['iteration']==best['iteration'] and delta['base_checkpoint_sha256']==ref['checkpoint_sha256']
    verifier=type(raw.ccf)();verifier.load_state_dict(delta['ccf_state_dict'],strict=True)
    assert all(torch.isfinite(v).all() for v in verifier.state_dict().values())
    assert best['iteration']==0 or torch.count_nonzero(verifier.head.weight)>0
    baseline=ref['validation_metrics']
    completed={'state':'completed','time':now(),'seed':0,'iterations':t.iteration,'budget_cap':LIMIT,
         'best_by_original_validation_mAP':best,'final_validation':validations[-1],
         'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'final_delta':str(final),'final_delta_sha256':sha(final),
         'ccf_parameters_changed':True,'source_inputs_unchanged':True,'frozen_state_unchanged':True,
         'delta_load_verified':True,'base_parameter_sha256':init['base_parameter_sha256'],
         'baseline_MSRA_validation':baseline,
         'difference_pp':{k:100*(best['metrics'][k]-baseline[k]) for k in ['mAP','mAUC','mS2']},
         'candidate_accepted':bool(best['metrics']['mAP']>baseline['mAP']+1e-10 and best['metrics']['mS2']>=baseline['mS2']-1e-10),
         'fallback_checkpoint':ref['checkpoint'],'test_evaluated':False,
         'loss_anchor_lambda':1.0,'temperature':1.0,'learning_rate':.0001,'schedule_total_steps':1470,
         'final_learning_rate':float(t.model.opt.get_lr()),
         'scope':'One combined LR/schedule/KL repair of selected seed0 frozen EI+MSRA; fresh CCF and additional1470 updates, not single-factor causal proof or matched cold-start baseline.'}
    save(dest/'completed.json',completed);print(json.dumps(completed),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['unit','preflight','train']);args=parser.parse_args()
    if args.mode=='unit':print(json.dumps(unit()))
    else:
        try:preflight() if args.mode=='preflight' else train()
        except Exception:
            folder=OUT/('preflight' if args.mode=='preflight' else 'screen')
            if OWNS_PHASE and not (folder/'failed.json').exists():
                save(folder/'failed.json',{'time':now(),'traceback':traceback.format_exc(),'automatic_retry':False})
            raise
