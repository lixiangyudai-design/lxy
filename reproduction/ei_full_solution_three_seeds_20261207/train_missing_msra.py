"""Train the two locked MSRA stages for one historical EI seed."""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
ROOT = TASK / 'code'
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import trainer as upstream
from reproduce import seed_all
from reproduction.msra_scale_condition_control_20261031 import model_control
from reproduction.msra_scale_condition_control_20261031.mean_validation import evaluate_mean, preserve_rng
from reproduction.shared_gate_control_20261019 import tensor_hash


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def run(seed, phase, attempt):
    source = read(HERE/'source_receipt_20261208.json')['data']
    config_source = source['shapes']['fusion']['config']
    base_ref = source['shapes']['fusion']['stages'][seed]
    base_path = Path(base_ref['path'])
    for stage in ('cfp', 'oct', 'fusion'):
        receipt = source['shapes'][stage]['receipts'][seed]
        training_receipt = read(receipt['path'])
        weight = source['shapes'][stage]['stages'][seed]
        assert sha(receipt['path']) == receipt['sha256'] and training_receipt['state'] == 'completed'
        assert training_receipt['seed'] == seed and training_receipt['checkpoint'] == weight['path']
        assert sha(weight['path']) == weight['sha256']
    assert sha(config_source['path']) == config_source['sha256']
    assert sha(source['public']['path']) == source['public']['sha256']
    assert sha(source['source']['path']) == source['source']['sha256']
    assert sha(source['trainer']['path']) == source['trainer']['sha256']
    assert os.environ.get('EI_USE_SDPA') == '1' and os.environ.get('ACCELERATE_MIXED_PRECISION') == 'bf16'
    config = read(config_source['path'])
    historical = read(ROOT/'reproduction/msra_scale_condition_control_20261031/protocol.json')
    for key in ('training_params','augmentation_params'):
        assert config[key] == historical[key], key

    trial_root = HERE/f'seed{seed}_{attempt}'
    destination = trial_root/phase
    destination.mkdir(parents=True, exist_ok=False)
    config['paths']['output_root'] = str(destination/'trainer')
    config_file = destination/'config.json'
    write(config_file, config)
    paths = dict(config['paths'], train_collection='mmc-amd_train_balance',
                 val_collection='mmc-amd_val', config_path=str(config_file))
    os.environ['DINOV2_B_CKPT'] = source['public']['path']
    torch.set_num_threads(4)
    seed_all(seed)

    initial = trial_root/'base'/'endpoint147_adapter.pt'
    reference_trace = read(trial_root/'base'/'training_batch_trace.json') if phase == 'rank' else []
    if phase == 'rank':
        receipt = read(trial_root/'base'/'completed.json')
        assert receipt['updates'] == 147 and receipt['seed'] == seed
        assert receipt['base_sha256'] == base_ref['sha256'] and receipt['adapter_sha256'] == sha(initial)
        assert len(reference_trace) == 147
    work = dict(ids=None)
    traces = []
    initialization = {}

    def load_base(model):
        model.load_state_dict(torch.load(base_path,map_location='cpu',weights_only=True,mmap=True),strict=True)
        model.requires_grad_(False)
        return model

    model_control.load_frozen_baseline = load_base

    def build(**kwargs):
        kwargs['run_num'] = seed
        process = model_control.build_control('A_MSRA',**kwargs)
        model = process.model
        if phase == 'rank':
            bundle = torch.load(initial,map_location='cpu',weights_only=True)
            model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
        frozen = tensor_hash((k,v) for k,v in model.state_dict().items() if not k.startswith('smsa_adapters.'))
        updated = tensor_hash(model.smsa_adapters.state_dict().items())
        initialization.update(frozen_state_sha256=frozen, adapter_before_sha256=updated)
        assert sum(v.numel() for v in model.smsa_adapters.parameters()) == 198016
        process.save_model = lambda _path: None  # The fixed update-147 endpoint is saved below.
        original_fit, original_backward = process.fit, process._backward

        def ranking_backward(original_loss):
            oct_scores = work['oct_scores'].float()
            unique = {}
            for index, record in enumerate(work['ids']):
                unique.setdefault(record, index)
            index = list(unique.values())
            y = work['labels'].to(oct_scores.device)[index]
            margin = (oct_scores[:,3]-oct_scores[:,2])[index]
            a,b = margin[y==2],margin[y==3]
            rank = F.softplus(a[None,:]-b[:,None]).mean() if a.numel() and b.numel() else margin.new_zeros(())
            loss = original_loss + 0.2*rank
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            original_backward(loss)
            work['loss'] = loss

        def fit(xs, ys, device, **kwargs):
            h = hashlib.sha256()
            for key in sorted(xs):
                h.update(xs[key].detach().cpu().contiguous().numpy().tobytes())
            trace = dict(step=len(traces)+1, ids=work['ids'], labels=ys.cpu().tolist(), augmented_input_sha256=h.hexdigest())
            if phase == 'rank' and trace != reference_trace[len(traces)]:
                raise ValueError(f'Paired data diverged at step {trace["step"]}')
            traces.append(trace)
            work['labels'] = ys
            hook = None
            if phase == 'rank':
                hook = model.second_backbones['1'].fc.register_forward_hook(
                    lambda _module,_args,output: work.update(oct_scores=output))
            try:
                score, loss = original_fit(xs,ys,device,**kwargs)
                if phase == 'rank':
                    loss = work.pop('loss')
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                for name, value in model.named_parameters():
                    if name.startswith('smsa_adapters.'):
                        assert value.grad is not None and torch.isfinite(value.grad).all()
                    else:
                        assert value.grad is None
                return score, loss
            finally:
                if hook is not None:
                    hook.remove()
                work.pop('labels',None)
                work.pop('oct_scores',None)

        if phase == 'rank':
            process._backward = ranking_backward
        process.fit = fit
        return process

    upstream.build_model = build
    capture = {}
    original_predict = upstream.Predictor.predict

    def predict(self,device):
        value = original_predict(self,device)
        capture['validation'] = value
        return value

    upstream.Predictor.predict = predict

    class FixedTrainer(upstream.Trainer):
        def validate(self):
            super().validate()
            ids, scores, labels = capture.pop('validation')
            assert len(set(ids))==len(ids)==79
            raw = self.accelerator.unwrap_model(self.model.model)
            with preserve_rng():
                data,_ = evaluate_mean(raw,self.val_loader,self.accelerator.device)
            assert np.array_equal(data['ids'],ids) and np.array_equal(data['labels'],labels)
            assert np.array_equal(data['single'],scores)
            np.savez_compressed(destination/f'validation_step{self.iteration:04d}.npz',**data)
            self.end = self.iteration >= 147

    class TraceLoader:
        def __init__(self,loader):
            self.loader = loader

        def __iter__(self):
            for batch in self.loader:
                work['ids'] = list(batch[0])
                yield batch

        def __getattr__(self,key):
            return getattr(self.loader,key)

    start = time.monotonic()
    train = FixedTrainer(paths,copy.deepcopy(config['training_params']),config['augmentation_params'],'-1')
    assert train.inter_val == 147 and train.accelerator.mixed_precision == 'bf16'
    train.train_loader = TraceLoader(train.train_loader)
    write(destination/'initialization.json',dict(seed=seed,phase=phase,base=base_ref,**initialization))
    train.train()
    assert train.iteration == len(traces) == 147
    raw = train.accelerator.unwrap_model(train.model.model)
    frozen_after = tensor_hash((k,v) for k,v in raw.state_dict().items() if not k.startswith('smsa_adapters.'))
    assert frozen_after == initialization['frozen_state_sha256']
    assert tensor_hash(raw.smsa_adapters.state_dict().items()) != initialization['adapter_before_sha256']
    output = destination/'endpoint147_adapter.pt'
    torch.save(dict(format='adapter_only_fixed_base_v1', arm='A_MSRA' if phase=='base' else 'CE_RANK',
                    seed=seed,base_checkpoint=str(base_path),base_checkpoint_sha256=base_ref['sha256'],
                    adapter_state={k:v.detach().cpu() for k,v in raw.smsa_adapters.state_dict().items()}),output)
    write(destination/'training_batch_trace.json',traces)
    write(destination/'completed.json',dict(seed=seed,phase=phase,updates=147,base_sha256=base_ref['sha256'],
        adapter_sha256=sha(output),frozen_state_unchanged=True,elapsed_seconds=round(time.monotonic()-start,2)))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('seed',type=int,choices=(1,2))
    args.add_argument('phase',choices=('base','rank'))
    args.add_argument('--attempt',default='run1')
    a=args.parse_args()
    run(a.seed,a.phase,a.attempt)
