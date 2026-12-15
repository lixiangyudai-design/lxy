"""Scale the already-audited centered median residual."""
import torch


def scale_median_residual(native_mean, original_corrected, counts, alpha):
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie between 0 and 1")
    native_mean = native_mean.float()
    residual = original_corrected - native_mean
    assert torch.count_nonzero(residual[counts <= 2]).item() == 0
    if alpha == 1.0:
        return original_corrected
    return native_mean + alpha * residual
