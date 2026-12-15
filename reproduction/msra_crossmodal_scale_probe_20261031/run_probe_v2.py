"""One synthetic check + one real-training-batch zero-update feasibility probe.

No optimizer, model checkpoint save, formal training, validation selection or
Test access. Disposable CPU fixture parameters are fixed, never fitted.
"""
from pathlib import Path
import argparse,copy,csv,gc,json,os,sys,time,traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=Path(__file__).resolve().parent
from reproduction.branch_diagnostic_20261019 import read,save,sha,now
from reproduction.msra_crossmodal_scale_probe_20261031.crossmodal_scale_adapter import attach_candidate
from reproduction.msra_crossmodal_scale_probe_20261031.probe_checks_v2 import synthetic,inspect_stages


def csvsave(path,rows):
    assert rows
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def real(dest):
    import torch
    import torch.nn.functional as F
    from reproduce import seed_all
    from data import build_dataloader
    from nets import build_model
    from reproduction.smsa_frozen_repair import load_frozen_baseline
    from reproduction.shared_gate_control_20261019 import tensor_hash
    assert read(OUT/'synthetic_v2/passed.json')['state']=='PASS'
    torch.set_num_threads(4);os.chdir(ROOT)
    assert os.environ['EI_USE_SDPA']=='1'
    settings=read(ROOT/'reproduction/settings.json')
    cfg=read(settings['configs']['fusion'])
    lock=read(OUT/'protocol.json')
    assert cfg['training_params']==lock['historical_training_params']
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    history=read(ROOT/'reproduction/innovation_seed0_smsa_frozen_repair_20261019/screen/initialization.json')
    sources=dict(history['source_input_sha256'])
    for p,h in sources.items():assert sha(p)==h,p
    for p in [Path(__file__),OUT/'crossmodal_scale_adapter.py',OUT/'probe_checks_v2.py',OUT/'protocol.json']:
        sources[str(p)]=sha(p)
    seed_all(0)
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    # Unbalanced official TRAIN only, deterministic eval preprocessing, 4-class coverage.
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],
                            'mmc-amd_train',cfg['paths']['mapping_path'],False)
    names=['no_amd','dry_amd','pcv','wet_amd']
    picks=[next(i for i,row in enumerate(loader.dataset.lst) if row[1]==c) for c in names]
    data=[loader.dataset[i] for i in picks]
    xs={k:torch.from_numpy(np.stack([r[1][k] for r in data])).float().cuda() for k in [0,1]}
    y=torch.tensor([r[2] for r in data],device='cuda');assert y.tolist()==[0,1,2,3]
    proc=build_model(tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model=load_frozen_baseline(proc.model)
    base_before=tensor_hash(model.state_dict().items())
    assert base_before=='b3c16dd016cbcefcc24ae6d3bf3916d289b28e8214afd41511903959ed6217a5'
    cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
    attach_candidate(model)
    assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
    new_before=tensor_hash(model.smsa_adapters.state_dict().items())
    model.cuda().eval()
    assert all(not m.training for m in model.modules())
    def forward(inputs):
        with torch.autocast('cuda',dtype=torch.bfloat16):return model(inputs)
    model._candidate_enabled=False
    with torch.inference_mode():original=forward(xs)
    model._candidate_enabled=True;model._candidate_capture=True
    output=forward(xs)
    differences={'fused':float((original[0]-output[0]).abs().max()),
                 'route':float((original[3]-output[3]).abs().max())}
    assert torch.equal(original[0],output[0]) and torch.equal(original[3],output[3])
    for index,label in [(1,'first'),(2,'second')]:
        for k in [0,1]:
            assert torch.equal(original[index][k],output[index][k])
            differences[label+'_'+str(k)]=float((original[index][k]-output[index][k]).abs().max())
    model._candidate_capture=False
    layout=copy.deepcopy(model._candidate_layout)
    captured=model._candidate_inputs
    assert set(captured)=={'0','1'}
    assert not F.cross_entropy(output[0].float(),y).requires_grad
    loss=sum(F.cross_entropy(output[2][k].float(),y) for k in [0,1])
    loss.backward()
    rows=[]
    for name,p in model.named_parameters():
        if not name.startswith('smsa_adapters.'):
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            norm=float(p.grad.norm());assert (norm>0)==name.endswith('up.weight'),(name,norm)
            rows.append(dict(parameter=name,gradient_norm=norm,initial_zero_up=True))
    csvsave(dest/'real_initial_gradient_norms.csv',rows)
    model.zero_grad(set_to_none=True)
    del original,output,loss
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    # Runtime feasibility at the historical batch size, NOT eight independent cases.
    xs8={k:v.repeat(2,1,1,1,1) for k,v in xs.items()};y8=y.repeat(2)
    output=forward(xs8)
    loss=sum(F.cross_entropy(output[2][k].float(),y8) for k in [0,1]);loss.backward()
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('smsa_adapters.'))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.smsa_adapters.parameters())
    memory=dict(max_allocated_bytes=torch.cuda.max_memory_allocated(),
                max_reserved_bytes=torch.cuda.max_memory_reserved(),
                total_bytes=torch.cuda.get_device_properties(0).total_memory,
                batch=8,repeated_four_case_probe=True)
    del output,loss,xs8
    model.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())
    assert tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))==base_before
    assert tensor_hash(model.smsa_adapters.state_dict().items())==new_before
    checks={};gradient_rows=[]
    for key,(patch,context) in captured.items():
        checks[key],g=inspect_stages(model.smsa_adapters[key],patch,context)
        gradient_rows.extend(dict(modality=key,**r) for r in g)
    csvsave(dest/'real_feature_fixture_gradient_norms.csv',gradient_rows)
    assert tensor_hash(model.smsa_adapters.state_dict().items())==new_before
    for p,h in sources.items():assert sha(p)==h,p
    save(dest/'passed.json',dict(state='PASS_INTERFACE_ONLY',time=now(),
        parameters_two_modalities=sum(p.numel() for p in model.smsa_adapters.parameters()),
        adapter_state_tensors=len(model.smsa_adapters.state_dict()),
        original_state_hash=base_before,new_parameters_hash_before_and_after=new_before,
        original_and_new_parameter_values_unchanged=True,all_gradients_cleared=True,
        cpu_cuda_rng_preserved_on_attach=True,initial_all_EI_outputs_exact=True,
        initialization_max_logit_differences=differences,layout=layout,
        initial_predictions_unchanged=True,real_train_cases=[str(r[0]) for r in data],
        batch8_memory_probe=memory,real_feature_fixed_fixture_checks=checks,
        original_final_fusion_loss_is_detached=True,auxiliary_gradient_path_verified=True,
        synthetic_fixture_response_is_not_trained_performance=True,
        real_multiOCT_pooling_integration='NOT_RUN; real I=1, synthetic B2/I3 shape-only check',
        validation_metrics='NOT_RUN',formal_training=False,optimizer_created=False,
        optimizer_updates=0,checkpoint_saved=False,test_access=False,
        source_input_sha256=sources))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['synthetic','real'])
    args=parser.parse_args();dest=OUT/(args.mode+'_v2')
    assert not dest.exists(),'Existing phase preserved; no automatic retry'
    dest.mkdir();started=time.monotonic()
    save(dest/'started.json',dict(time=now(),pid=os.getpid(),mode=args.mode,optimizer_updates=0))
    try:
        if args.mode=='synthetic':
            result,rows=synthetic();save(dest/'passed.json',result)
            csvsave(dest/'gradient_fixtures.csv',rows)
        else:real(dest)
        save(dest/'execution.json',dict(state='completed',elapsed_seconds=time.monotonic()-started,
                                      optimizer_updates=0,mode=args.mode))
        print(json.dumps(dict(mode=args.mode,state='PASS',elapsed_seconds=time.monotonic()-started)))
    except Exception:
        save(dest/'failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False,
                                    optimizer_updates=0))
        raise


if __name__=='__main__':main()
