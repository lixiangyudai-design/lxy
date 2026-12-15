"""Frozen zero-parameter PCV/wet writeback; all decision inputs are inference outputs."""
import numpy as np

PCV = 2
WET = 3


def confirm_oct_flip(base, patched, slice_logits, offsets):
    """Return [N,4] scores and a boolean acceptance flag per record."""
    base, patched, slice_logits, offsets = map(np.asarray, (base, patched, slice_logits, offsets))
    if base.ndim != 2 or base.shape[1] != 4 or patched.shape != base.shape:
        raise ValueError('Expected two aligned [records,4] logit arrays')
    if slice_logits.ndim != 2 or slice_logits.shape[1] != 4:
        raise ValueError('Expected [OCT slices,4] logits')
    if (offsets.ndim != 1 or len(offsets) != len(base)+1 or offsets.dtype.kind not in 'iu'
            or offsets[0] != 0 or offsets[-1] != len(slice_logits)
            or (np.diff(offsets.astype(np.int64)) <= 0).any()):
        raise ValueError('Expected one nonempty, ordered OCT bag per record')
    if not all(np.isfinite(x).all() for x in (base, patched, slice_logits)):
        raise ValueError('Non-finite logits')
    before = base.argmax(1)
    after = patched.argmax(1)
    changed = before != after
    if np.any(changed & (~np.isin(before, [PCV,WET]) | ~np.isin(after, [PCV,WET]))):
        raise ValueError('Frozen candidate proposed a flip outside PCV/wet')
    accepted = np.zeros(len(base), dtype=bool)
    for record in np.flatnonzero(changed):
        a, b = offsets[record:record+2]
        accepted[record] = np.any(slice_logits[a:b,after[record]] > slice_logits[a:b,before[record]])
    return np.where(accepted[:,None], patched, base), accepted

