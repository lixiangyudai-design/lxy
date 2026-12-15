"""Dual-OCT interpolation with an exact native midpoint."""

import numpy as np
import torch


def dual_predictions(data, original, weight):
    assert 0 <= weight <= 1
    counts, offsets = data["counts"], data["offsets"]
    assert np.array_equal(np.diff(offsets), counts)
    assert offsets[0] == 0 and offsets[-1] == len(data["slice_scores"])
    if weight == 0.5:
        return original.copy()
    dual = counts == 2
    first = offsets[:-1][dual]
    as_tensor = torch.from_numpy
    native = as_tensor(data["mean_oct"][dual]).float()
    if weight < 0.5:
        endpoint = as_tensor(data["slice_scores"][first]).float()
        fraction = 1.0 - 2.0 * weight
    else:
        endpoint = as_tensor(data["slice_scores"][first + 1]).float()
        fraction = 2.0 * weight - 1.0
    mixed_oct = (1.0 - fraction) * native + fraction * endpoint
    cfp = as_tensor(data["f"][dual]).float()
    route = as_tensor(data["g"][dual]).unsqueeze(-1)
    fused = (torch.stack((cfp, mixed_oct), dim=1) * route).sum(1).numpy()
    result = original.copy()
    result[dual] = fused
    assert np.isfinite(result).all() and np.array_equal(result[~dual], original[~dual])
    return result
