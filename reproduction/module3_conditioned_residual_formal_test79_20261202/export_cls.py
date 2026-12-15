"""Export the selected-path OCT CLS with the archived 610-chain evaluation setup."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent / 'ei_improved_three_module_factorial_20261130'
SPEC = importlib.util.spec_from_file_location('archived_matrix_export', MATRIX / 'export_matrix_inputs.py')
matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(matrix)


def export_cls_only(role, model, loader, adapters, coefficients, expected):
    if role != 'formal_test79':
        return {'skipped': True}
    results, features = {}, {}
    original_forward = matrix.frozen_forward
    for mode in ('base', 'rank'):
        model.smsa_adapters.load_state_dict(adapters[mode]['adapter_state'], strict=True)
        model._smsa_enabled = True
        state = matrix.archived.state(model)
        batches = []

        def observe(*args, **kwargs):
            result, cls, views = original_forward(*args, **kwargs)
            assert kwargs['pooled'] is not None and cls['1'].shape[1:] == (768,)
            batches.append(cls['1'].detach().float().cpu().numpy().copy())
            return result, cls, views

        with patch.object(matrix, 'frozen_forward', observe):
            results[mode] = matrix.gather(model, loader, mode)
        assert matrix.archived.state(model) == state
        features[mode] = np.concatenate(batches, axis=0)
        assert features[mode].shape == (79, 768) and np.isfinite(features[mode]).all()
    base, rank = (results[key] for key in ('base', 'rank'))
    keys = ('ids', 'labels', 'counts', 'offsets')
    assert all(np.array_equal(base[key], rank[key]) for key in keys)
    assert base['ids'].tolist() == [record for record, _ in expected]
    names = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
    assert [names[i] for i in base['labels']] == [label for _, label in expected]
    single, eligible, switched, _ = matrix.archived.select(
        coefficients, base['single'], rank['single'], base['slice_scores'], base['regions'], base['counts'], base['offsets'],
    )
    data = {key: base[key] for key in keys}
    data.update(m1_single=single, m1_eligible=eligible, m1_switched=switched,
                oct_mean_cls=np.where(switched[:, None], features['rank'], features['base']))
    slice_mask = np.repeat(switched, base['counts'])
    for key in ('f', 'mean_oct', 'g', 'slice_scores', 'maps'):
        mask = slice_mask if key in ('slice_scores', 'maps') else switched
        mask = mask.reshape((len(mask),) + (1,) * (base[key].ndim - 1))
        data[key] = np.where(mask, rank[key], base[key])
    model.smsa_adapters.load_state_dict(adapters['base']['adapter_state'], strict=True)
    output = HERE / 'formal_test79_cls.npz'
    with output.open('xb') as handle:
        np.savez_compressed(handle, **data)
    return dict(N=79, slices=int(base['offsets'][-1]), switched=int(switched.sum()), SHA256=matrix.archived.sha(output))


def save_receipt(name, value):
    with (HERE / name).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    with patch.object(matrix, 'export_role', export_cls_only), patch.object(matrix.archived, 'save', save_receipt):
        matrix.run()
