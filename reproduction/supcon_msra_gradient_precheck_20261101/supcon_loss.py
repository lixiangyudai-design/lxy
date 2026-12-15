"""Loss-only proposed EI adaptation. Static checked; torch execution NOT_RUN.

No projector, optimizer, training entry point, or cross-modality alignment.
Different-record positive pairs; CE sampling remains unchanged.
"""
import torch
from torch.nn import functional as F


def different_record_supcon(live_cls, labels, record_ids, temperature):
    """Single-view loss on online fc inputs. Never detach the returned graph.

    Duplicate record rows are represented by their first occurrence in this
    loss only. CE still uses every original batch row. Only anchors with at
    least one positive different record enter this loss's final mean.
    This reduction differs from the unmodified author's all-anchor mean.
    """
    assert live_cls.ndim == 2
    assert labels.ndim == 1 and len(labels) == len(live_cls) == len(record_ids)
    assert temperature > 0 and torch.isfinite(live_cls).all()
    seen = {}; keep = []
    for i, rid in enumerate(record_ids):
        if rid in seen:
            assert int(labels[i]) == int(labels[seen[rid]])
        else:
            seen[rid] = i; keep.append(i)
    index = torch.tensor(keep, dtype=torch.long, device=live_cls.device)
    unique_h = live_cls.index_select(0, index)
    unique_y = labels.index_select(0, index)
    n = len(keep)
    info = dict(batch_rows=len(record_ids), unique_records=n,
                duplicate_rows_removed_from_contrastive_term=len(record_ids)-n,
                retained_slots=keep, temperature=float(temperature))
    if n < 2:
        info.update(valid_anchors=0, directed_positive_pairs=0)
        return live_cls.sum()*0.0, info
    with torch.autocast(device_type=live_cls.device.type, enabled=False):
        h = F.normalize(unique_h.float(), p=2, dim=1, eps=1e-12)
        eye = torch.eye(n, dtype=torch.bool, device=h.device)
        positive = unique_y[:, None].eq(unique_y[None, :]) & ~eye
        valid = positive.any(dim=1)
        info.update(valid_anchors=int(valid.sum()),
                    directed_positive_pairs=int(positive.sum()))
        if not bool(valid.any()):
            # Still connected, but deliberately gives zero contrastive signal.
            return live_cls.float().sum()*0.0, info
        similarities = (h @ h.T) / temperature
        denominator = torch.logsumexp(similarities.masked_fill(eye, -torch.inf), dim=1)
        log_probability = similarities-denominator[:, None]
        selected = torch.where(positive, log_probability, torch.zeros_like(log_probability))
        per_anchor = -selected.sum(dim=1)/positive.sum(dim=1).clamp_min(1)
        return per_anchor[valid].mean(), info
