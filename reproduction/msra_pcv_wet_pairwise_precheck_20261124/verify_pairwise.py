"""Read-only pairwise-ranking check on the verified single-input MSRA exports."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = ROOT / 'reproduction'
TRAIN = REPRO / 'ei_current_three_module_ablation_sdpa_fixed_20261116'
DEV = REPRO / 'ei_mmc_legacy_three_modules_pooled_audit_20261123'
READOUT = REPRO / 'cdra_zero_update_precheck_20261113'
PCV, WET = 2, 3


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def authentic(path, sha, manifest):
    actual = sha256(path)
    assert actual == sha, path
    manifest[str(path.relative_to(ROOT))] = actual
    return path


def pair_differences(margin, labels):
    return margin[labels == WET, None] - margin[None, labels == PCV]


def cached_split_statistics(before, after):
    for k in ('ids', 'labels', 'counts', 'offsets', 'OCT_paths'):
        assert np.array_equal(before[k], after[k]), k
    labels = before['labels']
    assert len(labels) == len(set(before['ids']))
    result = {'records': len(labels), 'PCV': int((labels == PCV).sum()),
              'wet_AMD': int((labels == WET).sum())}
    for name, key in [('OCT', 'single_OCT_logits'), ('fused', 'single_logits')]:
        scores = [z[key].astype(np.float64) for z in (before, after)]
        margins = [v[:, WET]-v[:, PCV] for v in scores]
        selected = (labels == WET) | (labels == PCV)
        shift = float(np.mean((margins[1]-margins[0])[selected]))
        pair_matrices = [pair_differences(v, labels) for v in margins]
        uniform_matrix = pair_differences(margins[0]+shift, labels)
        assert np.allclose(pair_matrices[0], uniform_matrix, atol=1e-12, rtol=0)
        for split_name, matrix in zip(('MSRA_OFF', 'MSRA_ON'), pair_matrices):
            wins, ties, losses = [int(np.count_nonzero(k)) for k in (matrix>0, matrix==0, matrix<0)]
            result[f'{name}_{split_name}'] = {
                'pairs': matrix.size, 'concordant': wins, 'tied': ties, 'reversed': losses,
                'pairwise_auc': (wins+0.5*ties)/matrix.size,
                'pairwise_logistic_loss': float(np.logaddexp(0, -matrix).mean())
            }
        result[f'{name}_uniform_shift_witness'] = {
            'common_shift': shift,
            'max_pair_difference_error': float(np.max(np.abs(pair_matrices[0]-uniform_matrix))),
            'loss_difference': float(np.logaddexp(0, -uniform_matrix).mean()
                                     -np.logaddexp(0, -pair_matrices[0]).mean())
        }
    return result


def readout_gradient(cache, readout, receipt):
    # Analyze the original linear map in FP32, without creating a trainable head.
    # The BF16 CUDA backbone is not present. CLS gradients cannot recover the MSRA Jacobian.
    x = torch.from_numpy(cache['OCT_first_CLS']).requires_grad_()
    y = torch.from_numpy(cache['labels'])
    keys = {'oct_W': 'second_backbones.1.fc.weight', 'oct_b': 'second_backbones.1.fc.bias'}
    for name, source in keys.items():
        value = readout[name]
        pin = receipt['tensors'][source]
        assert tuple(value.shape) == tuple(pin['shape'])
        assert hashlib.sha256(value.tobytes()).hexdigest() == pin['sha256']
    w, b = (torch.from_numpy(readout[k]) for k in keys)
    assert not w.requires_grad and not b.requires_grad
    z = F.linear(x, w, b)
    margin = z[:, WET]-z[:, PCV]
    gap = pair_differences(margin, y)
    rank_loss = F.softplus(-gap).mean()
    ce_by_row = F.cross_entropy(z, y, reduction='none')
    ce = torch.stack([ce_by_row[y==k].mean() for k in range(4)]).mean()
    rank_logit_gradient = torch.autograd.grad(rank_loss, z, retain_graph=True)[0]
    rank_cls_gradient = torch.autograd.grad(rank_loss, x, retain_graph=True)[0]
    ce_cls_gradient = torch.autograd.grad(ce, x)[0]
    assert torch.isfinite(rank_cls_gradient).all()
    assert not rank_cls_gradient[y<PCV].any()
    assert torch.all(rank_logit_gradient[y==WET, WET] < 0)
    assert torch.all(rank_logit_gradient[y==PCV, WET] > 0)
    assert abs(rank_logit_gradient[:, WET].sum()) < 1e-6
    diff = (z.detach()-torch.from_numpy(cache['single_OCT_logits'])).abs()
    return {'method': 'CPU FP32 readout with verified original head and cached CLS',
            'logits_vs_historical_CUDA_BF16_max_abs': float(diff.max()),
            'logits_vs_historical_CUDA_BF16_mean_abs': float(diff.mean()),
            'rank_gradient_CLS_l2': float(rank_cls_gradient.norm()),
            'balanced_CE_gradient_CLS_l2': float(ce_cls_gradient.norm()),
            'CLS_gradient_cosine': float(F.cosine_similarity(rank_cls_gradient.flatten(),
                                                           ce_cls_gradient.flatten(), dim=0)),
            'records_with_nonzero_CLS_gradient': int((rank_cls_gradient.norm(dim=1)>0).sum()),
            'rank_gradient_WET_logit_sum': float(rank_logit_gradient[:, WET].sum()),
            'NO_AMD_and_dry_direct_rank_gradients_zero': True,
            'MSRA_parameter_gradients': 'NOT_RUN'}


def main():
    torch.set_num_threads(2)
    manifest = {}
    train_receipt = load_json(TRAIN/'verified_download/export_completed.json')['outputs']
    dev_receipt = load_json(DEV/'server_delivery.json')
    pin = load_json(TRAIN/'source_pins.json')
    receipt = load_json(READOUT/'readout_export_receipt.json')
    assert receipt['base_checkpoint_sha256'] == pin['base_checkpoint_SHA256']
    head = authentic(READOUT/'current_readout_state.npz', receipt['readout_sha256'], manifest)
    authentic(REPRO/'msra_scale_condition_control_20261031/verified_download/A_MSRA/endpoint147_adapter.pt',
              pin['adapter_SHA256'], manifest)
    output = {'sources': manifest, 'parameter_updates': 0, 'full_backbone_forwards': 0}
    for split in ('train', 'dev'):
        paths = []
        for state in ('OFF', 'ON'):
            if split == 'train':
                file = TRAIN/f'verified_download/MSRA_{state}_train610.npz'
                digest = train_receipt[f'MSRA_{state}']['SHA256']
            else:
                file = DEV/f'frozen_upstream/MSRA_{state}.npz'
                digest = dev_receipt[f'frozen_upstream/MSRA_{state}.npz']
            paths.append(authentic(file, digest, manifest))
        with (np.load(paths[0], allow_pickle=False) as before,
              np.load(paths[1], allow_pickle=False) as after):
            output[split] = cached_split_statistics(before, after)
            if split == 'train':
                with np.load(head, allow_pickle=False) as original_head:
                    output['training_CLS_gradient'] = readout_gradient(after, original_head, receipt)
    with (HERE/'results.json').open('x', encoding='utf-8') as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
