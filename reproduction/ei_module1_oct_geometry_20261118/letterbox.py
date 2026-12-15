"""Fixed centered OCT resize, using the original EI interpolation function."""
import math
import numpy as np


def letterbox(image, size, resize, pad_rgb):
    height, width, channels = image.shape
    target_w, target_h = size
    assert channels == 3 and height > 0 and width > 0
    scale = min(target_w / width, target_h / height)
    new_w = min(target_w, max(1, math.floor(width * scale + 0.5)))
    new_h = min(target_h, max(1, math.floor(height * scale + 0.5)))
    small = resize(image, (new_w, new_h))
    if (new_h, new_w) == (target_h, target_w):
        return small
    x, y = (target_w - new_w) // 2, (target_h - new_h) // 2
    output = np.empty((target_h, target_w, 3), dtype=small.dtype)
    output[...] = pad_rgb
    output[y:y+new_h, x:x+new_w] = small
    return output
