from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent;P=H.parent/'ei_fcanet_ei_interface_precheck_20261118';S=H.parent/'ei_correction_calibration_protocol_20261118'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
assert read(P/'real_precheck_status.json')['status']=='REAL_EI_PRECHECK_PASS_TRAINING_NOT_STARTED'
for name in ['gate.py','FcaNet_layer.py','AUTHOR_LICENSE']:
    with (H/name).open('xb') as f:f.write((P/name).read_bytes())
cfg=read(P/'下一组短程匹配对照固定配置.json')
cfg.update(status='LOCKED_AUTHORIZED_TWO_ARMS_ONLY',source_state_SHA256='95796dd7addd00bc0148238f8a2e29d8a6c160f056a607decc4f9881854ea52d',
    training_authorization='user continue after completed two-arm147 precheck',
    source_split_SHA256=sha(S/'split_execution.json'),source_execution_lock_SHA256=sha(S/'execution_lock.json'),
    train_reference_SHA256='4449231bd80fe3cf382a30917ce24e2f21cf7d3f42281758fa34f40a671a2df0',
    calibration_reference_SHA256='c32bfe39b8f37177ae8adf8c2bd635ff13993501a611d6605005edd28e4aff2e',
    gate_source_SHA256=sha(H/'gate.py'),author_source_SHA256=sha(H/'FcaNet_layer.py'),
    frozen_prefix_cache='FP32 pre-final-block original full sequence, preserving CLS/register/INT, system-disk .npy memmap',
    checkpoint_policy='only initial state hash and terminal147 gate state; no validation checkpoint selection',
    loss='original OCT second-stage CE; original EI gradients none',
    storage='/root/'+H.name,training_script='run.py')
assert cfg['fit']['updates_per_variant']==147 and len(cfg['variants'])==2
with (H/'protocol_locked.json').open('x',encoding='utf-8') as f:json.dump(cfg,f,ensure_ascii=False,indent=2)
with (H/'source_input_manifest.json').open('x',encoding='utf-8') as f:json.dump({str(q):sha(q) for q in [P/'real_precheck_status.json',P/'下一组短程匹配对照固定配置.json',P/'verified_download/completed.json',P/'multi_OCT_coverage/verified_download/completed.json']},f,ensure_ascii=False,indent=2)
print(json.dumps(dict(status='TWO_ARM_PROTOCOL_LOCKED',steps_per_arm=147)))
