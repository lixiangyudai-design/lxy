"""Frozen descriptive projection, NOT a patch classifier or lesion detector.

No modules are attached to EI. No trainable parameters or correction rules.
The original CLS classifier's directions define four axes; applying these
directions to patch tokens does not make their outputs calibrated class logits.
"""
import torch
from torch.nn import functional as F


@torch.inference_mode()
def summarize_tokens(tokens, weight, bias, *, grid, register_tokens, prompt_tokens):
    """Post-final-block, post-native-norm [B,L,768] -> [B,14].

    Exclude CLS/register/INT. Four centered projection means plus ten unique
    entries of the population covariance. These moments ignore patch order;
    they do NOT describe lesion positions or spatial topology.
    """
    assert tokens.ndim == 3 and tokens.shape[-1] == 768
    assert weight.shape == (4, 768) and bias.shape == (4,)
    height, width = map(int, grid)
    assert height > 0 and width > 0
    prefix = 1 + int(register_tokens)
    count = height * width
    assert tokens.shape[1] == prefix + count + int(prompt_tokens)
    patch = tokens[:, prefix:prefix+count].float()
    assert torch.isfinite(patch).all()
    with torch.autocast(tokens.device.type, enabled=False):
        # FP32 diagnostic projection, deliberately distinct from native BF16
        # classifier execution; never substituted into original EI prediction.
        scores = F.linear(patch, weight.float(), bias.float())
        scores = scores - scores.mean(dim=-1, keepdim=True)
        mean = scores.mean(dim=1)
        centered = scores - mean[:, None, :]
        cov = centered.transpose(1, 2) @ centered / count
        upper = torch.triu_indices(4, 4, device=tokens.device)
        summary = torch.cat([mean, cov[:, upper[0], upper[1]]], dim=-1)
    assert summary.shape == (len(tokens), 14) and torch.isfinite(summary).all()
    return summary


@torch.inference_mode()
def summarize_record(cfp_summary, oct_summaries):
    """One CFP + equal mean over valid OCT summaries -> 28 scalar features.

    Preserves single-view validity. No candidate selection or label input.
    """
    assert cfp_summary.shape == (14,)
    assert oct_summaries.ndim == 2 and oct_summaries.shape[1] == 14
    assert len(oct_summaries) >= 1
    return torch.cat([cfp_summary, oct_summaries.mean(dim=0)])


def unit():
    # Same CLS, same mean patch feature, different patch dispersion.
    # This establishes mathematical information capacity, NOT disease utility.
    tokens_a = torch.zeros(1, 1030, 768)
    tokens_b = tokens_a.clone()
    tokens_b[:, 5:517, 0] = 1
    tokens_b[:, 517:1029, 0] = -1
    w = torch.zeros(4, 768)
    w[0, 0], w[1, 0] = 1, -1
    b = torch.zeros(4)
    before = tokens_b.clone()
    kw = dict(grid=(32, 32), register_tokens=4, prompt_tokens=1)
    a = summarize_tokens(tokens_a, w, b, **kw)
    c = summarize_tokens(tokens_b, w, b, **kw)
    assert torch.equal(tokens_a[:, 0], tokens_b[:, 0])
    assert torch.equal(tokens_a[:, 5:1029].mean(1), tokens_b[:, 5:1029].mean(1))
    assert torch.equal(a[:, :4], c[:, :4]) and not torch.equal(a, c)
    assert torch.equal(tokens_b, before)
    # Special-token perturbations cannot leak into the descriptor.
    altered = tokens_b.clone()
    altered[:, :5] = 700
    altered[:, 1029:] = -900
    assert torch.equal(c, summarize_tokens(altered, w, b, **kw))
    # Patch permutation leaves these order-free statistics unchanged.
    shuffled = tokens_b.clone()
    shuffled[:, 5:1029] = tokens_b[:, 5:1029].flip(1)
    assert torch.equal(c, summarize_tokens(shuffled, w, b, **kw))
    one = summarize_record(c[0], c)
    assert torch.equal(one[:14], one[14:]) and one.shape == (28,)
    assert not a.requires_grad and not c.requires_grad
    return dict(
        status='SYNTHETIC_PASS_ONLY', shape=[1, 14], record_shape=[28],
        new_trainable_parameters=0, nonfinite_values=0,
        CLS_and_patch_mean_identical_but_covariance_distinct=True,
        special_tokens_excluded=True, patch_order_invariant=True,
        single_OCT_supported=True, input_mutations=0,
        real_EI_forward='NOT_RUN', disease_discrimination='NOT_TESTED',
        local_response_interpretation='Frozen class-direction projections, not calibrated patch disease probabilities'
    )


if __name__ == '__main__':
    import json
    print(json.dumps(unit(), indent=2))
