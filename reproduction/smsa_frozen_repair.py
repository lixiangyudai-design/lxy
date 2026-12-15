"""Conservative SMSA refinement: original selected EI checkpoint remains frozen."""
from pathlib import Path
import torch
from reproduction.branch_diagnostic_20261019 import read, sha
from reproduction.smsa_patch_adapter import attach_smsa_adapters, unit

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/'reproduction/innovation_seed0_smsa_patch_20261019/baseline_seed0_validation_reference.json'


def load_frozen_baseline(model):
    ref=read(REF)
    assert sha(ref['original_checkpoint'])==ref['original_checkpoint_sha256']
    state=torch.load(ref['original_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False)
    return model


def attach_frozen_adapters(model):
    assert all(not p.requires_grad for p in model.parameters())
    attach_smsa_adapters(model)
    assert all(p.requires_grad == n.startswith('smsa_adapters.') for n,p in model.named_parameters())
    return model


def repair_build_model(model_name, training_params, training, dataset_type, run_num):
    from nets import build_model
    from nets.processor import ProcessorEI
    proc=build_model(model_name,training_params,False,dataset_type,run_num)
    model=attach_frozen_adapters(load_frozen_baseline(proc.model))
    result=ProcessorEI(model,training_params,training)
    if training:
        for group in result.opt.optim.param_groups:
            group['params']=[p for p in group['params'] if p.requires_grad]
        assert {id(p) for g in result.opt.optim.param_groups for p in g['params']}=={id(p) for p in model.smsa_adapters.parameters()}
    return result
