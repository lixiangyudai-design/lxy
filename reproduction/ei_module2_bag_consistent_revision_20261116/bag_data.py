"""Explicit, ragged OCT bags around an existing MMC dataset; no new split."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class BagBatch:
    record_ids: tuple
    anchors: dict
    oct_bags: tuple
    labels: torch.Tensor
    oct_paths: tuple
    anchor_indices: tuple

    @property
    def counts(self):
        return tuple(len(bag) for bag in self.oct_bags)

    def to(self, device, dtype=torch.float32):
        return BagBatch(self.record_ids,
                        {k: v.to(device=device, dtype=dtype) for k, v in self.anchors.items()},
                        tuple(v.to(device=device, dtype=dtype) for v in self.oct_bags),
                        self.labels.to(device=device), self.oct_paths, self.anchor_indices)


class RecordOCTBags(Dataset):
    """Keep the source dataset's stage1 selection/augmentation policy.

    Stage2 always receives ALL OCT candidates, including during training.
    The selected anchor uses the same augmented tensor as its bag instance.
    No filenames are converted into patient, eye or visit identifiers.
    """
    def __init__(self, original_dataset, read_image=None):
        self.original = original_dataset
        if set(original_dataset.modality_idx) != {0, 1}:
            raise ValueError('This isolated interface requires CFP=0 and OCT=1')
        if read_image is None:
            from data.dataset import read_rgb_image
            read_image = read_rgb_image
        self.read_image = read_image

    def __len__(self):
        return len(self.original.lst)

    def __getitem__(self, index):
        rid, label = self.original.lst[index]
        parts = rid.split(',')
        if len(parts) != 2:
            raise ValueError('Expected the original CFP,OCT record format')
        candidates = tuple(sorted(parts[1].split()))
        if not candidates or len(set(candidates)) != len(candidates):
            raise ValueError('Empty bag or duplicate path reference; do not silently alter records')
        chosen = self.original.get_img_paths(rid)
        if set(chosen) != {0, 1} or any(len(v) != 1 for v in chosen.values()):
            raise ValueError('Original first-stage policy must select one input per modality')
        full = [Path(self.original.img_root)/p for p in candidates]
        # This is a path membership check, never an identity inference.
        anchor = [p.resolve() for p in full].index(Path(chosen[1][0]).resolve())
        cfp = self.original.aug_img(self.read_image(chosen[0][0]), 0)
        bag = np.stack([self.original.aug_img(self.read_image(p), 1) for p in full])
        cfp = torch.from_numpy(np.ascontiguousarray(cfp)).float()[None]
        bag = torch.from_numpy(np.ascontiguousarray(bag)).float()
        return dict(record_id=rid, anchors={0: cfp, 1: bag[anchor:anchor+1]},
                    oct_bag=bag, label=self.original.get_gt(label.split(',')),
                    oct_paths=candidates, anchor_index=anchor)


def collate_bags(records):
    if not records:
        raise ValueError('Empty batch')
    return BagBatch(tuple(r['record_id'] for r in records),
                    {k: torch.stack([r['anchors'][k] for r in records]) for k in [0, 1]},
                    tuple(r['oct_bag'] for r in records),
                    torch.as_tensor([r['label'] for r in records], dtype=torch.long),
                    tuple(r['oct_paths'] for r in records),
                    tuple(r['anchor_index'] for r in records))
