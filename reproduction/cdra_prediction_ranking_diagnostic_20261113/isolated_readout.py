"""Original six frozen head/router tensors and unchanged centered median operator."""
import torch
from torch import nn


class FrozenReadout(nn.Module):
    def __init__(self, state, median_operator):
        super().__init__()
        self.cfp_head = nn.Linear(768, 4)
        self.oct_head = nn.Linear(768, 4)
        self.route = nn.Linear(1536, 2)
        with torch.no_grad():
            for module, prefix in [(self.cfp_head, 'cfp'), (self.oct_head, 'oct'), (self.route, 'route')]:
                module.weight.copy_(torch.as_tensor(state[prefix + '_W']))
                module.bias.copy_(torch.as_tensor(state[prefix + '_b']))
        self.median = median_operator
        self.requires_grad_(False)
        self.eval()

    def forward(self, cfp, oct_images, valid, native_bf16=False):
        # Mean is taken over actual instances, never over padding. The original
        # norm-output replacement casts the pooled CLS back to native BF16.
        bags = [row[mask] for row, mask in zip(oct_images, valid)]
        pooled = torch.stack([bag.mean(0) for bag in bags])
        f = cfp.to(torch.bfloat16) if native_bf16 else cfp
        o = pooled.to(torch.bfloat16) if native_bf16 else pooled
        with torch.autocast(cfp.device.type, dtype=torch.bfloat16, enabled=native_bf16):
            sf = self.cfp_head(f)
            native_o = self.oct_head(o)
            # Reclassify every UPDATED image, not a score from an old cache.
            # Match the historical slot-major B-record head calls, including
            # first-instance padding which is excluded from each valid score bag.
            slot_scores = []
            for slot in range(oct_images.shape[1]):
                source = torch.where(valid[:, slot, None], oct_images[:, slot], oct_images[:, 0])
                source = source.to(torch.bfloat16) if native_bf16 else source
                slot_scores.append(self.oct_head(source).float())
            dense_scores = torch.stack(slot_scores, 1)
            scores = [row[mask] for row, mask in zip(dense_scores, valid)]
            g = torch.softmax(self.route(torch.cat([f, o], 1).detach()), 1)
        corrected = self.median(native_o, scores)
        branches = torch.stack([sf.float(), corrected], 1)
        prediction = (branches.detach() * g.unsqueeze(-1)).sum(1)
        fusion_for_loss = (branches * g.detach().unsqueeze(-1)).sum(1)
        if not torch.equal(prediction, fusion_for_loss):
            raise AssertionError('Training and inference readout logits differ')
        return dict(CFP=sf.float(), OCT=native_o.float(), corrected=corrected,
                    per_image_scores=scores, route=g, prediction=prediction,
                    fusion_for_loss=fusion_for_loss, pooled=pooled)
