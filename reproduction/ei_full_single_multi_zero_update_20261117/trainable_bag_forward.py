"""Train-capable ragged forward using original EI modules and detach boundaries.

No optimizer, loss change, new parameter or source-model monkey patch.
Candidate passes retain the original batch layout to permit exact replay.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class TrainableBagForward(nn.Module):
    def __init__(self, ei, activation_checkpointing=False):
        super().__init__()
        if hasattr(ei, 'smsa_adapters'):
            raise ValueError('This foundational comparison uses original EI without MSRA')
        self.ei = ei
        self.activation_checkpointing = activation_checkpointing

    def _first(self, modality, images):
        module = self.ei.first_backbones[str(modality)]
        def forward(value):
            return module({modality: value}, return_features=True)
        if self.activation_checkpointing and torch.is_grad_enabled():
            return checkpoint(forward, images, use_reentrant=False, preserve_rng_state=True)
        return forward(images)

    def _second(self, modality, images, prompt):
        ei = self.ei
        module = ei.second_backbones[str(modality)]
        name = ei.backbone_names[str(modality)]
        b, count, c, h, w = images.shape
        if count != 1:
            raise ValueError('One candidate per record per pass; bag aggregation is explicit')
        x = ei.forward_pre_blocks(images.reshape(b, c, h, w), module.backbone, name)
        x = x.reshape(b, 1, -1, ei.proj_dim)
        if self.activation_checkpointing and torch.is_grad_enabled():
            # Same concatenation/order as EIFusion.forward_blocks. Only the
            # storage/recomputation policy differs; the actual blocks are reused.
            x = torch.cat([x, prompt.unsqueeze(1)], dim=2)
            _, _, length, dim = x.shape
            x = x.reshape(b, length, dim)
            for block in module.backbone.blocks:
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=True)
        else:
            x = ei.forward_blocks(x, module.backbone, name, prompt.unsqueeze(1))
            x = x.reshape(b, x.shape[2], ei.proj_dim)
        x = ei.forward_post_blocks(x, module.backbone, name)
        return x[:, 0]

    def forward(self, batch, mode='mean', return_details=False):
        if mode not in ('single', 'mean'):
            raise ValueError('Only the predeclared single and arithmetic-mean arms exist')
        b = len(batch.oct_bags)
        if b < 1 or set(batch.anchors) != {0, 1} or len(batch.record_ids) != b:
            raise ValueError('Malformed record-aligned batch')
        if any(batch.anchors[m].shape[:2] != (b, 1) for m in (0, 1)):
            raise ValueError('First-stage inputs require exactly one anchor per modality')
        for i, bag in enumerate(batch.oct_bags):
            if bag.ndim != 4 or len(bag) < 1:
                raise ValueError('Each record requires a nonempty [K,C,H,W] OCT bag')
            if not 0 <= batch.anchor_indices[i] < len(bag):
                raise ValueError('Invalid OCT anchor index')
            if not torch.equal(bag[batch.anchor_indices[i]], batch.anchors[1][i, 0]):
                raise ValueError('First-stage anchor differs from its augmented bag image')
        first_scores, first_cls, prompts = {}, {}, {}
        for m in (0, 1):
            score, feature = self._first(m, batch.anchors[m])
            first_scores[m] = score
            first_cls[m] = feature[:, :1]
        for m in (0, 1):
            prompts[m] = torch.cat([self.ei.projs_cls[f'{m}_{other}'](first_cls[other])
                                    for other in (0, 1) if other != m], dim=1)
        cfp_cls = self._second(0, batch.anchors[0], prompts[0])
        if mode == 'single':
            oct_cls = self._second(1, batch.anchors[1], prompts[1])
            feature_bags = [oct_cls[i:i+1] for i in range(b)]
        else:
            groups = [[] for _ in range(b)]
            for slot in range(max(batch.counts)):
                images = torch.stack([bag[slot] if slot < len(bag) else bag[0]
                                      for bag in batch.oct_bags])[:, None].contiguous()
                current = self._second(1, images, prompts[1])
                for i, bag in enumerate(batch.oct_bags):
                    if slot < len(bag):
                        groups[i].append(current[i])
            feature_bags = [torch.stack(group) for group in groups]
            oct_cls = torch.stack([bag.mean(dim=0) for bag in feature_bags])
        second_scores = {0: self.ei.second_backbones['0'].fc(cfp_cls),
                         1: self.ei.second_backbones['1'].fc(oct_cls)}
        route_input = torch.cat([cfp_cls, oct_cls], dim=1).detach()
        route = self.ei.route(route_input).softmax(dim=1)
        fused = (torch.stack([second_scores[m] for m in (0, 1)], dim=1).detach()
                 * route.unsqueeze(-1)).sum(dim=1)
        outputs = (fused, first_scores, second_scores, route) if self.ei.route_sup is not None else (fused, first_scores, second_scores)
        if not return_details:
            return outputs
        mask = torch.arange(max(batch.counts), device=oct_cls.device)[None] < torch.tensor(batch.counts, device=oct_cls.device)[:, None]
        return outputs, dict(CFP_CLS=cfp_cls, pooled_OCT_CLS=oct_cls,
                             OCT_CLS_bags=feature_bags, INT_prompts=prompts,
                             candidate_mask=mask, counts=batch.counts)
