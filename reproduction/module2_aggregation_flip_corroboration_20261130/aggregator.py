"""Require OCT support for changes to the existing single-view decision."""
import numpy as np


def supported_aggregation(single, aggregate, counts, offsets, slice_logits):
    assert single.shape == aggregate.shape == (len(counts), 4)
    assert slice_logits.shape == (offsets[-1], 4)
    assert len(offsets) == len(counts) + 1 and offsets[0] == 0
    assert np.array_equal(np.diff(offsets), counts) and np.all(counts >= 1)
    assert all(np.isfinite(array).all() for array in (single, aggregate, slice_logits))
    prefer_aggregate = aggregate.argmax(1)
    proposed = single.argmax(1) != prefer_aggregate
    per_slice_support = slice_logits.argmax(1) == np.repeat(prefer_aggregate, counts)
    votes = np.add.reduceat(per_slice_support.astype(np.int64), offsets[:-1])
    permit = (counts >= 2) & (~proposed | (2 * votes > counts))
    result = np.where(permit[:, None], aggregate, single)
    assert np.array_equal(result[permit], aggregate[permit])
    assert np.array_equal(result[~permit], single[~permit])
    assert np.array_equal(result.argmax(1) != single.argmax(1), permit & proposed)
    return result, votes, permit
