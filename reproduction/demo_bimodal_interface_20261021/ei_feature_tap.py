"""Temporary final-norm hooks; no replacement of EI forward or MSRA blocks.

Capture complete second-stage token streams to the last norm, then slice CLS,
register, patch and INT with explicit layout checks. This tap is not a trainer.
"""
import torch


class EIFeatureTap:
    def __init__(self, model, batch_size, images_per_case=1, expected_patches=1024):
        if set(model.second_backbones.keys()) != {'0', '1'}:
            raise ValueError('This two-modal audit requires second_backbones0=CFP,1=OCT')
        self.model = model
        self.batch_size, self.images = batch_size, images_per_case
        self.expected_patches = expected_patches
        self.raw = {}
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError('Tap already active')
        for key in ['0', '1']:
            backbone = self.model.second_backbones[key].backbone
            registers = int(getattr(backbone, 'num_register_tokens', 0))
            self.handles.append(backbone.norm.register_forward_hook(self._hook(key, registers)))
        return self

    def _hook(self, key, registers):
        def capture(module, args, output):
            if key in self.raw:
                raise RuntimeError('Expected exactly one norm call per second backbone')
            if not torch.is_tensor(output) or output.ndim != 3:
                raise ValueError('Expected final normalized token tensor')
            prefix = 1+registers
            prompt = len(self.model.second_backbones)-1
            length = prefix+self.expected_patches+prompt
            if output.shape[:2] != (self.batch_size*self.images, length):
                raise ValueError(f'Unexpected EI token layout{tuple(output.shape)}; expectedBI={self.batch_size*self.images},L={length}')
            # Snapshot protects the original output against downstream mutation.
            self.raw[key] = (output.detach().clone(), prefix, prompt)
        return capture

    def materialize(self):
        if torch.is_inference_mode_enabled():
            raise RuntimeError('Materialize outside inference_mode before training the new head')
        if set(self.raw) != {'0', '1'}:
            raise RuntimeError('Both second stages must have completed')
        result = {}
        for key, (raw, prefix, prompt) in self.raw.items():
            # clone OUTSIDE inference_mode so a trainable projection can save inputs.
            value = raw.clone().reshape(self.batch_size, self.images, raw.shape[1], raw.shape[2]).mean(1)
            result[key] = {'cls': value[:, 0].contiguous(),
                           'patches': value[:, prefix:prefix+self.expected_patches].contiguous(),
                           'layout': {'CLS': 1, 'registers': prefix-1, 'patches': self.expected_patches, 'INT': prompt}}
        return result

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.raw.clear()
