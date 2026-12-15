"""Read-only, exact-path resource inventory. Never imports torch or runs a model."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time

ROOT = Path('/root/autodl-tmp/ei_reproduction_20261017')
CODE = ROOT / 'code'
START = time.monotonic()
FILES = [
    CODE / 'nets/ei_fusion.py', CODE / 'nets/base_net.py',
    CODE / 'nets/processor.py', CODE / 'data/dataset.py',
    CODE / 'reproduction/smsa_patch_adapter.py',
    CODE / 'reproduction/msra_scale_condition_control_20261031/model_control.py',
    CODE / 'reproduction/msra_supcon_paired_screen_20261101/CE_ONLY/fusion_loss_control.json',
    CODE / 'reproduction/nkm_ei_integration_resume_20261103/resume_protocol.json',
    CODE / 'reproduction/msra_scale_condition_control_20261031/A_MSRA/endpoint147_adapter.pt',
    ROOT / 'out/mmc-amd_train_balance/Models/mmc-amd_val/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json/runs_0/best_model.pkl',
    CODE / 'datasplit/mmc-amd_train_balance/anno.txt',
    CODE / 'datasplit/mmc-amd_val/anno.txt',
    CODE / 'datasplit/mapping_mmc-amd.json',
    CODE / 'reproduction/demo_metric_audit_20261022/single_label_metrics.py',
    CODE / 'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/train_per_OCT_CLS.npz',
    CODE / 'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/val_per_OCT_CLS.npz',
    CODE / 'reproduction/lmf_integration_zero_train_20261104/paired_train_CLS.npz',
    CODE / 'reproduction/lmf_integration_zero_train_20261104/paired_val_CLS.npz',
    CODE / 'reproduction/proker_zero_optimizer_interface_20261105/train_baseline_readout.npz',
    CODE / 'reproduction/proker_zero_optimizer_interface_20261105/val_baseline_readout.npz',
    CODE / 'reproduction/cmsa_frozen_ei_equivalence_20261105/reference_live_outputs.npz',
]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    rows = []
    for p in FILES:
        row = dict(path=str(p), exists=p.is_file())
        if p.is_file():
            row.update(bytes=p.stat().st_size, sha256=digest(p))
        rows.append(row)
    config_path = FILES[6]
    config = None
    allowed_path_fields = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding='utf-8-sig'))
        # Return only known train/val/root configuration; never inspect a Test path.
        paths = config.get('paths', {})
        for name in ['img_root', 'image_root', 'data_root', 'mapping_path']:
            if isinstance(paths.get(name), str):
                allowed_path_fields[name] = paths[name]
        tp = config.get('training_params', {})
        for name in ['dinov2_b_ckpt', 'first_stage_model_dir', 'single_modal_model_dir']:
            if isinstance(tp.get(name), str):
                allowed_path_fields[name] = tp[name]
    path_status = []
    for name, value in allowed_path_fields.items():
        p = Path(value)
        row = dict(field=name, path=value, exists=p.exists(), is_directory=p.is_dir())
        if p.is_file():
            row.update(bytes=p.stat().st_size, sha256=digest(p))
        path_status.append(row)
    arrays = []
    import numpy as np
    for path in FILES:
        if path.suffix == '.npz' and path.is_file():
            with np.load(path, allow_pickle=False) as z:
                arrays.append(dict(path=str(path), arrays={k: dict(shape=list(z[k].shape), dtype=str(z[k].dtype)) for k in z.files}))
    version = {}
    for name in ['torch', 'numpy', 'timm', 'accelerate', 'scikit-learn']:
        try:
            version[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version[name] = 'NOT_INSTALLED'
    print(json.dumps(dict(
        root=str(ROOT), files=rows, allowed_config_paths=path_status,
        arrays=arrays, versions=version, elapsed_seconds=time.monotonic()-START,
        model_imports=0, model_forwards=0, training_updates=0,
        source_modified=False, Test_access=False,
        scope='Exact known paths only; no image contents or directory scan; no recursive project scan'
    ), ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
