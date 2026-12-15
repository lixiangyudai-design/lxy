"""Ragged second-stage means with live autograd; original EI is not edited.

This is a deterministic eval-mode interface, usable with autograd enabled.
It is not a drop-in replacement for ProcessorEI.fit, which expects two tensors.
No optimizer, parameter update, loss reweighting or reliability gate is provided.
Temporary hooks make this single-call / non-concurrent by design.
"""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def capture_and_override(ei, anchor_oct):
    state = dict(override=None, cls={}, prompts={})
    handles = []
    def anchor(module, args):
        return ({1: anchor_oct},)
    handles.append(ei.first_backbones['1'].register_forward_pre_hook(anchor))
    for key in ['0', '1']:
        def capture(module, args, out, key=key):
            if key == '1' and state['override'] is not None:
                value = state['override'].to(dtype=out.dtype)
                out = torch.cat([value[:, None], out[:, 1:]], dim=1)
            # No detach: auxiliary classification must reach every valid instance.
            state['cls'][key] = out[:, 0]
            return out
        handles.append(ei.second_backbones[key].backbone.norm.register_forward_hook(capture))
    for key in ei.projs_cls:
        def prompt(module, args, out, key=key):
            state['prompts'][key] = out
        handles.append(ei.projs_cls[key].register_forward_hook(prompt))
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


class BagMeanForward(nn.Module):
    """One shared train/eval aggregation path, zero added parameters.

    EI's eval state is required to keep INT/CFP contexts deterministic across
    candidate passes. Eval does NOT disable gradients. Choosing trainable EI
    parameters and the future update budget remains an external decision.
    """
    def __init__(self, ei):
        super().__init__()
        self.ei = ei
        self._active = False
        if hasattr(ei, 'smsa_adapters'):
            raise ValueError('Use the original no-MSRA EI for this controlled revision')

    def forward(self, batch, mode='mean', return_details=False):
        if mode not in ['single', 'mean', 'legacy_median_eval_only']:
            raise ValueError('Unknown predeclared aggregation mode')
        if self._active:
            raise RuntimeError('Temporary hooks cannot be shared by concurrent calls')
        if any(module.training for module in self.ei.modules()):
            raise RuntimeError('Set EI to eval explicitly; this does not freeze parameters or disable autograd')
        if set(batch.anchors) != {0, 1} or len(batch.record_ids) != len(batch.oct_bags):
            raise ValueError('Malformed record-aligned batch')
        x = batch.anchors; size = len(batch.oct_bags)
        if x[0].shape[0] != size or x[1].shape[0] != size or x[1].shape[1] != 1:
            raise ValueError('Each record needs exactly one first-stage OCT anchor')
        for i, bag in enumerate(batch.oct_bags):
            if bag.ndim != x[1].ndim-1 or len(bag) < 1 or bag.device != x[1].device:
                raise ValueError('Expected a nonempty [K,C,H,W] bag per record')
            if not 0 <= batch.anchor_indices[i] < len(bag):
                raise ValueError('Invalid anchor index')
            if not torch.equal(x[1][i, 0], bag[batch.anchor_indices[i]]):
                raise ValueError('Stage1 anchor must be the exact same augmented candidate tensor')
        self._active = True
        try:
            if mode == 'single':
                outputs = self.ei(x)
                return (outputs, {'counts': batch.counts}) if return_details else outputs
            with capture_and_override(self.ei, x[1]) as state:
                def run(inputs, override=None):
                    state.update(override=override, cls={}, prompts={})
                    result = self.ei(inputs)
                    return result, dict(state['cls']), dict(state['prompts'])
                # Use sorted slot0 for stage2 while preserving the ORIGINAL
                # stage1 selected anchor, including random anchors in training.
                first_view = torch.stack([bag[0] for bag in batch.oct_bags])[:, None].contiguous()
                base, first_cls, prompts = run({0: x[0], 1: first_view})
                features = [[first_cls['1'][i]] for i in range(size)]
                scores = [[base[2][1][i]] for i in range(size)]
                validity = torch.arange(max(batch.counts), device=x[1].device)[None] < torch.tensor(batch.counts, device=x[1].device)[:, None]
                for slot in range(1, max(batch.counts)):
                    views = torch.stack([bag[slot] if slot < len(bag) else bag[0] for bag in batch.oct_bags])[:, None].contiguous()
                    other, cls, pr = run({0: x[0], 1: views})
                    if not torch.equal(other[2][0], base[2][0]) or not torch.equal(cls['0'], first_cls['0']):
                        raise RuntimeError('CFP changed between candidate passes')
                    if not all(torch.equal(pr[k], prompts[k]) for k in prompts):
                        raise RuntimeError('INT context changed between candidate passes')
                    for i, bag in enumerate(batch.oct_bags):
                        if slot < len(bag):
                            features[i].append(cls['1'][i]);scores[i].append(other[2][1][i])
                bags = [torch.stack(v) for v in features]
                pooled = torch.stack([bag.mean(0) for bag in bags])
                outputs, cls, pr = run(x, pooled)
                if not torch.equal(cls['1'], pooled) or not torch.equal(cls['0'], first_cls['0']):
                    raise RuntimeError('Postnorm mean/CFP readout mismatch')
                if not all(torch.equal(pr[k], prompts[k]) for k in prompts):
                    raise RuntimeError('Final INT context changed')
                if mode == 'legacy_median_eval_only':
                    if torch.is_grad_enabled():
                        raise RuntimeError('Legacy median is inference-only; do not introduce a new fusion-gradient path')
                    from reproduction.ei_dsmil_patch_interface_20261108.median_readout import CenteredMedianEvidence
                    corrected = CenteredMedianEvidence()(outputs[2][1], [torch.stack(v) for v in scores])
                    fused = (torch.stack([outputs[2][0].float(), corrected], 1)*outputs[3].unsqueeze(-1)).sum(1)
                    outputs = (fused, outputs[1], {0: outputs[2][0], 1: corrected}, outputs[3])
                detail = dict(counts=batch.counts, candidate_mask=validity, pooled_OCT_CLS=pooled,
                              OCT_CLS_bags=bags, OCT_score_bags=[torch.stack(v) for v in scores],
                              CFP_CLS=cls['0'], INT_prompts=pr)
                return (outputs, detail) if return_details else outputs
        finally:
            self._active = False


def original_ei_loss_parts(outputs, labels, config):
    """Pure loss construction, mirroring ProcessorEI; never calls backward.

    The original prior_gaps and detach boundaries remain unchanged. This helper
    enables a future isolated loop without creating an optimizer in this revision.
    """
    fused, first, second, route = outputs
    parts = {'fusion': F.cross_entropy(fused, labels)*config['mm_loss_weight']}
    for stage, values, weight in [('first', first, config['first_single_loss_weight']),
                                  ('second', second, config['second_single_loss_weight'])]:
        for modality in [0, 1]:
            parts[f'{stage}_{modality}'] = F.cross_entropy(values[modality], labels)*weight
    if config.get('route_sup') != 'ce' or not config.get('score_sup', False):
        raise ValueError('Only the verified current EI supervised-route configuration is supported')
    performance = torch.stack([F.cross_entropy(second[m], labels, reduction='none') for m in [0, 1]])
    prior = torch.as_tensor(config['prior_gaps'], device=labels.device, dtype=performance.dtype)[:, None]
    target = (performance*prior).argmin(0).detach()
    if config.get('route_loss_impl', 'nll') != 'nll':
        raise ValueError('Only the verified NLL route loss is supported')
    parts['route'] = F.nll_loss(torch.log(route+1e-8), target)*config['route_sup_loss_weight']
    return parts
