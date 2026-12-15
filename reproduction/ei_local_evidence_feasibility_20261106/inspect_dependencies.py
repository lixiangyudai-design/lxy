"""Read only train/val references, selected loader dependencies and file stats."""
from pathlib import Path
import collections
import hashlib
import json

C = Path('/root/autodl-tmp/ei_reproduction_20261017/code')

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''):
            h.update(b)
    return h.hexdigest()

def info(p):
    p = Path(p)
    return dict(path=str(p), exists=p.is_file(), **(dict(bytes=p.stat().st_size, sha256=sha(p)) if p.is_file() else {}))

def main():
    config = json.loads((C/'reproduction/msra_supcon_paired_screen_20261101/CE_ONLY/fusion_loss_control.json').read_text())
    tp = config['training_params']; mp = tp['model_params']
    extra = [C/'nets/models.py', C/'reproduction/smsa_frozen_repair.py',
             C/'reproduction/branch_diagnostic_20261019.py',
             C/'reproduction/msra_crossmodal_scale_probe_20261031/crossmodal_scale_adapter.py',
             C/'reproduction/innovation_seed0_smsa_patch_20261019/baseline_seed0_validation_reference.json']
    extra += [Path(p) for p in mp['pretrained_configs']]
    extra += [Path(p)/'runs_0/best_model.pkl' for p in mp['pretrained_ckpts']]
    # Import availability without importing model modules, and without bytecode writes.
    repo = [C/'dinov2/hub/backbones.py', C/'dinov2/models/vision_transformer.py']
    rows = [info(p) for p in extra + repo]
    image_root = Path(config['paths']['image_root'])
    formal = {}
    import numpy as np
    for split, folder in [('train','mmc-amd_train_balance'), ('val','mmc-amd_val')]:
        anno = C/'datasplit'/folder/'anno.txt'
        raw = [line.rstrip('\r\n').split('\t') for line in anno.open() if line.strip()]
        assert all(len(r) == 2 for r in raw)
        unique = dict(raw); assert all(unique[r] == y for r, y in raw)
        refs = []
        for rid in unique:
            parts = rid.split(','); assert len(parts) == 2
            refs += [p for group in parts for p in group.split(' ')]
        # Only stat paths named by formal non-Test records; no image reads or hashes.
        missing = [p for p in sorted(set(refs)) if not (image_root/p).is_file()]
        cache = C/'reproduction/lmf_integration_zero_train_20261104'/f'paired_{split}_CLS.npz'
        with np.load(cache, allow_pickle=False) as z:
            mapping = json.loads((C/'datasplit/mapping_mmc-amd.json').read_text())
            labels_match = all(int(y) == mapping[unique[str(r)]] for r, y in zip(z['ids'], z['labels']))
            counts_match = all(int(k) == len(str(r).split(',')[1].split(' ')) for r, k in zip(z['ids'], z['candidate_counts']))
            formal[split] = dict(annotation=info(anno), rows=len(raw), unique_records=len(unique),
                class_counts_unique=dict(collections.Counter(unique.values())),
                referenced_unique_paths=len(set(refs)), missing_files=missing,
                cache_ids_match=set(z['ids'].tolist())==set(unique),
                cache_labels_match=labels_match, cache_candidate_counts_match=counts_match)
    second = C/'reproduction/ei_oct_centered_median_live_verify_20261104'
    second_files = [info(p) for p in sorted(second.iterdir()) if p.is_file() and p.suffix in ['.py','.json','.npz'] and 'test' not in p.name.lower()] if second.is_dir() else []
    print(json.dumps(dict(dependencies=rows, formal_nonTest_data=formal,
        existing_second_module_files=second_files,
        image_contents_read=0, image_hashes_computed=0, model_forwards=0,
        training_updates=0, Test_access=False), ensure_ascii=False), flush=True)

if __name__ == '__main__': main()
