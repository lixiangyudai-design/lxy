"""Load the release strictly and verify the frozen OCT vision encoder on CPU."""

import json

import timm
import torch

from download_verified import ROOT, SHA256, TARGET, verify
from upstream_vit import vit_base_patch16


def main():
    if not verify(TARGET):
        raise ValueError('Checkpoint SHA256 or size differs from the official release')
    torch.set_num_threads(2)
    checkpoint = torch.load(TARGET, map_location='cpu', weights_only=True)
    if set(checkpoint).intersection(('head.weight', 'head.bias')) != {'head.weight', 'head.bias'}:
        raise ValueError('The release does not have the head layout described in the source')
    head_shapes = {name: list(checkpoint.pop(name).shape) for name in ('head.weight', 'head.bias')}

    model = vit_base_patch16(img_size=224, num_classes=0, representation_method='cls_token').eval()
    model.load_state_dict(checkpoint, strict=True)
    model.requires_grad_(False)
    # A deterministic synthetic sample confirms the interface without reading clinical images.
    sample = torch.linspace(0, 1, 224 * 224, dtype=torch.float32).reshape(1, 1, 224, 224).repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    with torch.inference_mode():
        # Call the author's feature method directly because current timm's parent
        # forward passes an attention-mask argument introduced after this source.
        output = model.forward_features((sample - mean) / std)
    if output.shape != (1, 768) or not torch.isfinite(output).all() or output.requires_grad:
        raise ValueError('Invalid frozen encoder output')
    receipt = dict(checkpoint_sha256=SHA256, strict_encoder_load=True,
                   released_head_shapes=head_shapes, eval_mode=not model.training,
                   input_shape=list(sample.shape), output_shape=list(output.shape), dtype=str(output.dtype),
                   device=str(output.device), encoder_parameters=sum(parameter.numel() for parameter in model.parameters()),
                   entrypoint='forward_features',
                   torch_version=torch.__version__, timm_version=timm.__version__, synthetic_inputs_only=True,
                   training=False, mmc_amd_prediction=False)
    with (ROOT / 'encoder_check.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
