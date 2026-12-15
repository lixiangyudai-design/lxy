"""Isolated source-image detail-view contract. No file/image/model loader.

Not a full S2 reproduction: no multiscale token-map stitching or concatenation.
Not imported by EI. Planning uses only dimensions and opaque record/image IDs.
The caller must supply the existing EI resize operation and fixed eval pixels.
"""
from dataclasses import dataclass
import numpy as np
import torch

ENCODER_SIZE = 448


@dataclass(frozen=True)
class Crop:
    index: int
    y0: int
    y1: int
    x0: int
    x1: int


def _axis_starts(extent, side):
    if not isinstance(extent,int) or extent < side or side < 1:
        raise ValueError('Invalid extent/side')
    starts=list(range(0,extent-side+1,side))
    if starts[-1] != extent-side:
        starts.append(extent-side)
    return starts


def plan_crops(height, width):
    """One fixed geometry: maximal <=448 squares, edge-anchored full coverage.

    Overlap at the last row/column is explicit. No padding, aspect distortion,
    label, confidence, attention, or image content is used to choose coordinates.
    For a shorter side <448, crop that square then resize both controls to448.
    """
    if not all(isinstance(n,int) and n>0 for n in (height,width)):
        raise ValueError('Positive integer dimensions required')
    side=min(ENCODER_SIZE,height,width)
    boxes=[]
    for y in _axis_starts(height,side):
        for x in _axis_starts(width,side):
            boxes.append(Crop(len(boxes),y,y+side,x,x+side))
    return boxes


def global_pixels(image, resize):
    """Exact resize/clip order of EI eval augmentation; no random transforms."""
    if image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('HWC RGB required')
    pixels=image.copy()
    if pixels.shape[:2] != (ENCODER_SIZE,ENCODER_SIZE):
        pixels=resize(pixels,(ENCODER_SIZE,ENCODER_SIZE))
    pixels[pixels>255]=255;pixels[pixels<0]=0
    return pixels


def ei_tensor(image, resize):
    pixels=global_pixels(image,resize)
    value=np.multiply(pixels,1/255.0)
    value=(value-[.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]
    # Match the actual loader's subsequent .float().contiguous().
    return torch.from_numpy(np.ascontiguousarray(value.transpose(2,0,1))).float().contiguous()


def paired_pixels(image, resize):
    """Return unmodified source copy and matched 448-down/up degraded image.

    Both share the original coordinate frame. The degraded arm includes two
    interpolations; its difference is not proof of clinical detail or causality.
    """
    height,width=image.shape[:2]
    g=global_pixels(image,resize)
    degraded=g.copy() if (height,width)==(448,448) else resize(g,(width,height))
    return image.copy(),degraded


def view_tensor(image,crop,resize):
    if not (0<=crop.y0<crop.y1<=image.shape[0] and 0<=crop.x0<crop.x1<=image.shape[1]):
        raise ValueError('Crop outside original frame')
    if crop.y1-crop.y0 != crop.x1-crop.x0:
        raise ValueError('Only explicitly square crops are admitted')
    return ei_tensor(image[crop.y0:crop.y1,crop.x0:crop.x1].copy(),resize)


def dispatch_contract(view_rows, prompts_by_record, encode, microbatch=2):
    """Pass [b,1,3,448,448] and corresponding [b,1,768] INT to a callback.

    Audit invokes this ONLY with a synthetic callback. It is not a real EI
    forward implementation. Preserve explicit record/image/crop/condition
    provenance on returned rows; never flatten crops into OCT candidate bags.
    """
    if microbatch<1:
        raise ValueError('microbatch must be positive')
    outputs=[]
    for start in range(0,len(view_rows),microbatch):
        rows=view_rows[start:start+microbatch]
        x=torch.stack([r['tensor'] for r in rows]).unsqueeze(1).contiguous()
        pr=torch.stack([prompts_by_record[r['record_id']] for r in rows]).contiguous()
        assert x.shape==(len(rows),1,3,448,448) and pr.shape==(len(rows),1,768)
        assert x.dtype==torch.float32 and not x.requires_grad and not pr.requires_grad
        assert torch.isfinite(x).all() and torch.isfinite(pr).all()
        tokens=encode(x,pr,rows)
        cls,patch=split_ei_tokens(tokens)
        for j,r in enumerate(rows):
            outputs.append(dict(record_id=r['record_id'],image_index=r['image_index'],
                crop_index=r['crop_index'],condition=r['condition'],cls=cls[j].clone(),
                patch_shape=tuple(patch[j].shape)))
    return outputs


def split_ei_tokens(tokens):
    # Historical exact layout: CLS0, reg1:5, Patch5:1029, appended INT1029.
    # A future real export MUST reconfirm this on the exact live model.
    if tokens.ndim!=3 or tokens.shape[1:]!=(1030,768):
        raise ValueError('Expected traced EI layout [B,1030,768]')
    if not torch.isfinite(tokens).all():
        raise ValueError('Nonfinite tokens')
    return tokens[:,0],tokens[:,5:1029]
