"""Read-only CPU checks of this completed run; writes new audit records only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib
import json
from datetime import datetime
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

TASK = Path('/root/autodl-tmp/ei_reproduction_20261017')
OUT = TASK / 'code/reproduction/innovation_seed0_smsa_frozen_repair_20261019'
SCREEN = OUT / 'screen'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while data := f.read(8 * 1024 * 1024):
            h.update(data)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def measure(scores, labels):
    labels = np.asarray(labels)
    require(np.issubdtype(labels.dtype, np.integer), 'Noninteger labels')
    require(scores.shape == (79, 4) and labels.shape == (79,), 'Bad validation shapes')
    require(np.isfinite(scores).all(), 'Nonfinite validation scores')
    cm = confusion_matrix(labels, scores.argmax(axis=1), labels=[0, 1, 2, 3])
    recall, specificity, s2 = [], [], []
    for c in range(4):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        se, sp = float(tp / (tp + fn)), float(tn / (tn + fp))
        recall.append(se)
        specificity.append(sp)
        s2.append(2 * se * sp / (se + sp) if se + sp else 0.)
    ap = [average_precision_score(labels == c, scores[:, c]) for c in range(4)]
    auc = [roc_auc_score(labels == c, scores[:, c]) for c in range(4)]
    return {'mAP': float(np.mean(ap)), 'mAUC': float(np.mean(auc)), 'mS2': float(np.mean(s2)),
            'recall': recall, 'specificity': specificity, 'class_S2': s2,
            'confusion_matrix': cm.tolist(), 'accuracy': float(np.trace(cm) / cm.sum())}


def main():
    import torch
    require(not (OUT / 'frozen_server_completion_audit.json').exists(), 'Audit already exists; inspect it first')
    done, init, started = [read(SCREEN / n) for n in ['completed.json', 'initialization.json', 'started.json']]
    require(int((TASK / 'logs/smsa_frozen_seed0_screen_20261019_v2.exit').read_text()) == 0, 'Bad exit')
    active=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try: args=proc.joinpath('cmdline').read_bytes().split(bytes([0]))
        except (FileNotFoundError,PermissionError,ProcessLookupError): continue
        if any(Path(a.decode(errors='replace')).name=='smsa_frozen_seed0_20261019.py' for a in args) and b'train' in args: active.append(proc.name)
    require(not active, 'Training command still active')
    require(not (SCREEN / 'failed.json').exists(), 'Failure record exists')
    require(done['state'] == 'completed' and done['seed'] == 0 and done['iterations'] == 1470, 'Incomplete run')
    require(all(done[k] is True for k in ['adapter_parameters_changed','source_inputs_unchanged','frozen_state_unchanged']), 'Invalid completion integrity')
    require(done['test_evaluated'] is False and started['test_evaluated'] is False, 'Test boundary')
    require(init['new_parameters'] == 198016, 'Wrong parameter count')
    require(init['base_parameter_sha256'] == read(OUT/'preflight/passed.json')['initial_original_parameter_sha256'], 'Initial base hash changed')
    require(init['same_seed0_unimodal_weights'] and init['preflight_initial_state_matches'], 'Initialization mismatch')
    require(sha(TASK / 'code/reproduction/smsa_patch_adapter.py') == '883aa490a478c53e9acfd123a6c947b2b9d8624c1be089f6f6147baffc7c0515', 'Gate source changed')
    require(sha(TASK/'code/reproduction/smsa_frozen_seed0_20261019.py')=='6b7df6b94d97f7d01f49f61aa9c0dc4ef8e23c649caf61bc07670c84e5c0a1b3','Runner changed')
    require(sha(TASK/'code/reproduction/smsa_frozen_repair.py')=='cb15fcde05b324cdbb3f65afde38b7cad409c8a90e51dc97cb95ee3948824cf9','Helper changed')
    for p, h in init['source_input_sha256'].items():
        require(sha(Path(p)) == h, 'Changed source/input: ' + p)
    cp = Path(done['checkpoint'])
    require(cp.is_relative_to(OUT / 'outputs'), 'Unexpected checkpoint scope')
    require(sha(cp) == done['checkpoint_sha256'], 'Checkpoint hash mismatch')
    state = torch.load(cp, map_location='cpu', weights_only=True, mmap=True)
    ref=read(OUT/'baseline_seed0_validation_reference.json')
    require(sha(Path(ref['original_checkpoint']))==ref['original_checkpoint_sha256'],'Baseline checkpoint changed')
    original=torch.load(ref['original_checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    base_keys={k for k in state if not k.startswith('smsa_adapters.')}
    require(base_keys==set(original),'Original tensor key set changed')
    for k,v in original.items():
        require(state[k].shape==v.shape and state[k].dtype==v.dtype and torch.equal(state[k],v),'Original tensor changed: '+k)
    original_tensor_count=len(original)
    del original
    gates = {k: v for k, v in state.items() if k.startswith('smsa_adapters.')}
    require(sum(v.numel() for v in gates.values()) == 198016, 'Missing checkpoint gate parameters')
    require(all(v.device.type == 'cpu' and torch.isfinite(v).all() for v in gates.values()), 'Invalid gate tensors')
    require(len(gates) == 28, 'Wrong number of adapter tensors')
    for modality in ['0', '1']:
        prefix = 'smsa_adapters.' + modality + '.'
        require(tuple(gates[prefix+'down.weight'].shape) == (64,768), 'Down shape')
        require(tuple(gates[prefix+'up.weight'].shape) == (768,64), 'Up shape')
        if done['best_by_original_validation_mAP']['iteration']>0:
            require(torch.count_nonzero(gates[prefix+'up.weight']).item() > 0, 'Up unchanged from zero')
        for name,kernel in [('local_dwc',3),('global_dwc_s',5),('global_dwc_m',7),('global_dwc_l',9)]:
            require(tuple(gates[prefix+'smsa.'+name+'.weight'].shape)==(16,1,kernel), 'SMSA shape')
            require(tuple(gates[prefix+'smsa.'+name+'.bias'].shape)==(16,), 'SMSA bias shape')
        for name in ['norm_h','norm_w']:
            for parameter in ['weight','bias']:
                require(tuple(gates[prefix+'smsa.'+name+'.'+parameter].shape)==(64,), 'Norm shape')
    gate_stats = {k: {'shape': list(v.shape), 'norm': float(v.float().norm()), 'nonzero': int(torch.count_nonzero(v))} for k, v in gates.items()}
    del state, gates
    validations = []
    identity = None
    for step in range(0, 1471, 147):
        p = SCREEN / f'validation_step{step:04d}'
        record = read(p.with_suffix('.json'))
        with np.load(p.with_suffix('.npz'), allow_pickle=False) as z:
            ids, labels, scores = z['ids'], z['labels'], z['scores']
        require(len(set(ids.tolist())) == 79, 'Duplicate validation cases')
        if identity is None:
            identity = (ids.copy(), labels.copy())
        require(np.array_equal(ids, identity[0]) and np.array_equal(labels, identity[1]), 'Validation cases/order changed')
        metrics = measure(scores, labels)
        require(record['iteration'] == step, 'Validation step mismatch')
        for k, v in metrics.items():
            require(np.allclose(v, record['metrics'][k], atol=1e-10, rtol=0), f'Metric mismatch {step} {k}')
        validations.append({'iteration': step, 'metrics': metrics, 'raw_sha256': sha(p.with_suffix('.npz')), 'class_AP': [float(average_precision_score(labels==c, scores[:,c])) for c in range(4)]})
    require(len(list(SCREEN.glob('validation_step*.npz'))) == 11, 'Unexpected validation count')
    best = max(validations, key=lambda row: row['metrics']['mAP'])
    require(best['iteration'] == done['best_by_original_validation_mAP']['iteration'], 'Wrong checkpoint-selection step')
    for k in ['mAP', 'mAUC', 'mS2']:
        require(abs(best['metrics'][k] - done['best_by_original_validation_mAP']['metrics'][k]) < 1e-10, 'Best metric mismatch')
    ref = read(OUT / 'baseline_seed0_validation_reference.json')
    require(ref['best_iteration'] == 441 and ref['validation_cases'] == 79, 'Invalid historical reference')
    b = ref['validation_metrics']
    for k,v in b.items(): require(np.allclose(validations[0]['metrics'][k],v,atol=1e-10,rtol=0),'Step0 baseline mismatch: '+k)
    differences = {k: 100 * (best['metrics'][k] - b[k]) for k in ['mAP', 'mAUC', 'mS2']}
    require(all(abs(differences[k] - done['difference_pp'][k]) < 1e-10 for k in differences), 'Difference mismatch')
    accepted=best['metrics']['mAP']>b['mAP'] and best['metrics']['mS2']>=b['mS2']
    require(accepted==done['candidate_accepted'],'Acceptance rule mismatch')
    report = {'state': 'verified', 'candidate_accepted':accepted,'original_tensors_exactly_equal':original_tensor_count,'frozen_state_unchanged':True, 'time': datetime.now().astimezone().isoformat(), 'pipeline_exit': 0,
              'completed_time': done['time'], 'seed': 0, 'iterations': 1470,
              'checkpoint': str(cp), 'checkpoint_sha256': done['checkpoint_sha256'],
              'all_source_input_hashes_match': True, 'cpu_checkpoint_adapter_stats': gate_stats,
              'validation_points_independently_verified': validations, 'best': best,
              'historical_reference': ref, 'difference_pp': differences, 'final': validations[-1],
              'recall_difference_pp': (100 * (np.array(best['metrics']['recall']) - b['recall'])).tolist(),
              'new_test_evaluated': False, 'gpu_inference_performed_by_audit': False,
              'limitations': ['One exploratory seed selected after viewing historical Test.',
                              'Starts from original full EI best441 with extra1470 adapter-only updates; not matched cold-start baseline.',
                              'Best selected by raw validation mAP; mS2 did not select checkpoint.',
                              'Validation effects do not establish Test effects, robustness or novelty.']}
    with (OUT / 'frozen_server_completion_audit.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    package = OUT / 'frozen_verified_small_results.zip'
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.json', '.npz', '.md', '.csv', '.py'] and p.stat().st_size < 5 * 1024 * 1024]
    files += [TASK / 'code/reproduction/smsa_patch_adapter.py', TASK / 'code/reproduction/smsa_frozen_seed0_20261019.py', TASK / 'code/reproduction/smsa_frozen_repair.py', Path(__file__)]
    files += [TASK / f'logs/smsa_frozen_seed0_screen_20261019_v2.{s}' for s in ['log', 'exit', 'pid']]
    manifest = {}
    with zipfile.ZipFile(package, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            name = str(p.relative_to(TASK))
            z.write(p, name)
            manifest[name] = sha(p)
        z.writestr('MANIFEST.json', json.dumps(manifest, indent=2))
    print(json.dumps({'state': 'verified', 'completed_time': done['time'], 'best': best, 'difference_pp': differences,
                      'recall_difference_pp': report['recall_difference_pp'], 'final': validations[-1], 'zip': str(package), 'zip_sha256': sha(package), 'zip_bytes': package.stat().st_size}))


if __name__ == '__main__':
    main()
