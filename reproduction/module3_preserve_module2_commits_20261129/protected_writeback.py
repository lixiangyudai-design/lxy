"""Only guard Module 3's writeback; retain original Module 2 logits on committed rows."""
import numpy as np


def guarded_writeback(m2_logits, m3_proposed_logits, m3_accepted, m2_committed):
    base = np.asarray(m2_logits)
    proposal = np.asarray(m3_proposed_logits)
    accepted = np.asarray(m3_accepted)
    committed = np.asarray(m2_committed)
    if base.ndim != 2 or base.shape[1] != 4 or proposal.shape != base.shape:
        raise ValueError("Expected aligned [N, 4] logits")
    if accepted.shape != (len(base),) or committed.shape != accepted.shape:
        raise ValueError("Expected aligned one-dimensional flag arrays")
    if accepted.dtype.kind != "b" or committed.dtype.kind != "b":
        raise ValueError("Writeback flags must be Boolean")
    final = accepted & ~committed
    return np.where(final[:, None], proposal, base), final
