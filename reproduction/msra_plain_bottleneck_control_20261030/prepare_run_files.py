"""Build an isolated control entry by minimal edits to the historical screen."""
from pathlib import Path
import ast,hashlib,json,shutil

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
old=ROOT/'reproduction/smsa_frozen_seed0_20261019.py'
original=old.read_text(encoding='utf-8')
s=original
s=s.replace('Frozen-original-EI SMSA refinement','Frozen-original-EI plain bottleneck control')
s=s.replace('ROOT = Path(__file__).resolve().parents[1]','ROOT = Path(__file__).resolve().parents[2]')
s=s.replace('from reproduction.smsa_frozen_repair import attach_frozen_adapters, repair_build_model, load_frozen_baseline, unit',
 'from reproduction.msra_plain_bottleneck_control_20261030.control_helper import attach_frozen_adapters, repair_build_model, load_frozen_baseline, unit')
s=s.replace("OUT = ROOT / 'reproduction/innovation_seed0_smsa_frozen_repair_20261019'","OUT = ROOT / 'reproduction/msra_plain_bottleneck_control_20261030'")
start=s.index('def context():');end=s.index('\n\ndef preflight():',start)
context='''def context():
    import torch
    from reproduce import seed_all
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA') == '1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    settings = read(ROOT / 'reproduction/settings.json')
    cfg = read(settings['configs']['fusion'])
    locked = read(OUT / 'protocol.json')
    assert cfg['training_params'] == locked['training_params']
    assert cfg['augmentation_params'] == locked['augmentation_params']
    os.environ['DINOV2_B_CKPT'] = settings['base_checkpoint']
    assert settings['collections'][:2] == ['mmc-amd_train_balance','mmc-amd_val']
    historical = read(OUT / 'historical_initialization.json')
    files = dict(historical['source_input_sha256'])
    for path,digest in files.items():
        assert sha(path) == digest, 'Historical input changed: ' + path
    for path in [Path(__file__), OUT/'plain_adapter.py', OUT/'control_helper.py',
                 OUT/'protocol.json', OUT/'baseline_seed0_validation_reference.json',
                 OUT/'historical_start_val.npz', OUT/'historical_initialization.json']:
        files[str(path)] = sha(path)
    seed_all(0)
    return settings,cfg,files
'''
s=s[:start]+context+s[end:]
s=s.replace('198016','196608')
s=s.replace("assert sum(v for k, v in probe.items() if k.startswith(key + '.smsa.')) > 0", "assert probe[key + '.down.weight'] > 0")
s=s.replace("cfg_path = dest / 'fusion_seed0_smsa_patch.json'", "cfg_path = dest / 'fusion_seed0_plain_control.json'")
# Preserve historical raw-mAP selection while storing canonical softmax metrics.
s=s.replace('metrics = measure(scores, labels)', '''metrics = measure(scores, labels)
            from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
            canonical = evaluate(scores, labels)['metrics']['softmax']''')
s=s.replace("assert all(abs(metrics[k]-reference[k])<1e-10 for k in ['mAP','mAUC','mS2'])", """assert all(abs(metrics[k]-reference[k])<1e-10 for k in ['mAP','mAUC','mS2'])
                historical = np.load(OUT/'historical_start_val.npz',allow_pickle=False)
                assert np.array_equal(names,historical['ids'])
                assert np.array_equal(labels,historical['labels'])
                assert np.array_equal(scores,historical['scores']), 'Step0 historical EI output differs'""")
s=s.replace("'best_validation_mAP': float(self.metric)", "'canonical_softmax_metrics': canonical, 'best_validation_mAP': float(self.metric)")
s=s.replace("'same_seed0_unimodal_weights': True", "'start_from_original_EI_best441': True, 'same_seed0_unimodal_source_dependencies': True")
s=s.replace('only196608 SMSA adapter parameters trained','only196608 plain LN-Down-GELU-Up adapter parameters trained')
s=s.replace("'candidate_accepted': bool(best['metrics']['mAP'] > baseline['mAP'] + 1e-10 and best['metrics']['mS2'] >= baseline['mS2'] - 1e-10)","'beats_original_EI_historical_rule_only': bool(best['metrics']['mAP'] > baseline['mAP'] + 1e-10 and best['metrics']['mS2'] >= baseline['mS2'] - 1e-10)")
assert 'def context()' in s and '.smsa.' not in s and 'parents[2]' in s
dest=OUT/'screen_control.py';assert not dest.exists();ast.parse(s);dest.write_text(s,encoding='utf-8')

oldfiles=ROOT/'reproduction/smsa_root_cause_preparation_20261019/frozen_verified_small'
for src,name in [(oldfiles/'screen/initialization.json','historical_initialization.json'),
                 (oldfiles/'baseline_seed0_validation_reference.json','baseline_seed0_validation_reference.json'),
                 (oldfiles/'screen/validation_step0000.npz','historical_start_val.npz'),
                 (OUT/'fixed_protocol.json','protocol.json')]:
    assert not (OUT/name).exists();shutil.copyfile(src,OUT/name)

launch=(ROOT/'reproduction/smsa_root_cause_preparation_20261019/run_frozen_phase.py').read_text(encoding='utf-8')
launch=launch.replace('One exclusive SMSA phase','One exclusive ordinary-bottleneck phase')
launch=launch.replace('innovation_seed0_smsa_frozen_repair_20261019','msra_plain_bottleneck_control_20261030')
launch=launch.replace("'logs/smsa_frozen_seed0_' + folder + '_20261019_v2'","'logs/plain_bottleneck_seed0_' + folder + '_20261030'")
launch=launch.replace("'reproduction/smsa_frozen_seed0_20261019.py'","'reproduction/msra_plain_bottleneck_control_20261030/screen_control.py'")
ast.parse(launch);(OUT/'run_phase.py').write_text(launch,encoding='utf-8')
(OUT/'entry_derivation.json').write_text(json.dumps({'historical_entry':str(old),'historical_entry_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),'new_entry':str(dest),'changes':['new namespace and imports','plain adapter count','historical inputs pinned','strict saved step0 outputs','preserve raw-mAP selection, additionally save softmax metrics','same preflight32/Trainer/Accelerate/budget'],'formal_training_started':False},indent=2),encoding='utf-8')
print('Prepared isolated entry, fixed protocol, historical evidence and exclusive launcher.')
