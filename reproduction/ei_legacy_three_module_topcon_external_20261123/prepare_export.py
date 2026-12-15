"""Generate isolated external exporter from the exact historical frozen forward."""
from pathlib import Path
import hashlib
H=Path(__file__).resolve().parent
P=H.parent/'ei_formal_Test_fixed8_20261116'
original=P/'export_frozen_inputs.py'
s=original.read_text(encoding='utf-8')
s=s.replace('import os,sys,json,hashlib,time,traceback,argparse,subprocess,shutil','import os,sys,json,hashlib,time,traceback,argparse,subprocess,shutil')
# Retain the exact engine loop; do not copy or execute the old Test entrypoint.
prefix=s.split('@torch.inference_mode()\ndef main(phase):',1)[0]
start=s.index("    model=proc.model.cuda().eval().requires_grad_(False)")
end=s.index("    save('completed.json'",start)
body=s[start:end]
left=body.index("            if phase=='train_gate':")
right=body.index("            file=OUT/",left)
body=body[:left]+body[right:]
src=prefix+'''
@torch.inference_mode()
def main(image_root):
    global OUT,PHASE
    PHASE='topcon_external';phase=PHASE;OUT=HERE/'frozen_upstream'
    plan=rj(HERE/'external_protocol.json')
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    pins=rj(HERE.parent/'ei_formal_Test_fixed8_20261116/source_pins.json')
    assert pins['base_checkpoint_SHA256']==plan['base_checkpoint_SHA256']
    assert pins['adapter_SHA256']==plan['adapter_SHA256']
    for rel,h in pins['code_SHA256'].items():
        q=ROOT/rel;assert sha(q)==h,rel;READ[str(q)]=h
    gate=rj(HERE.parent/'ei_formal_Test_fixed8_20261116/readout_preflight_passed.json')
    assert gate['state']=='PASS_ALL8_EXACT_TRAIN_SOURCE_REPLAY' and len(gate['checks'])==16
    source=rj(I/'protocol.json');cfg=rj(source['configuration']);ref=rj(source['resume_reference'])
    assert sha(ref['base_checkpoint'])==pins['base_checkpoint_SHA256']==ref['base_checkpoint_sha256']
    assert sha(ref['current_adapter_reference']['path'])==pins['adapter_SHA256']==ref['current_adapter_reference']['sha256']
    READ[ref['base_checkpoint']]=pins['base_checkpoint_SHA256']
    READ[ref['current_adapter_reference']['path']]=pins['adapter_SHA256']
    mapping=rj(Path(cfg['paths']['mapping_path']))
    assert mapping==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    q=HERE/'collections/topcon_external/anno.txt'
    assert sha(q)==plan['annotation_SHA256'];pairs=records(q)
    ids0=np.asarray([x[0] for x in pairs])
    labels0=np.asarray([mapping[x[1]] for x in pairs],dtype=np.int64)
    assert len(set(ids0))==len(ids0)==229
    cohort=rj(HERE/'cohort.json');assert READ[str(HERE/'cohort.json')]==plan['cohort_SHA256']
    for (rid,y),record in zip(pairs,cohort,strict=True):
        assert rid==record['cfp']+','+' '.join(record['oct']) and y==record['truth']
        assert all((image_root/p).is_file() for p in [record['cfp'],*record['oct']])
    image_hashes=rj(HERE/'image_manifest.json')
    assert READ[str(HERE/'image_manifest.json')]==plan['image_manifest_SHA256']
    expected_images={p for rec in cohort for p in [rec['cfp'],*rec['oct']]}
    assert set(image_hashes)==expected_images
    assert all(sha(image_root/p)==v['SHA256'] for p,v in image_hashes.items())
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert not active,'GPU is in use'
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tp=dict(cfg['training_params']);tp['num_workers']=0;os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    paths_cfg=cfg['paths'].copy();paths_cfg.update(collection_root=str(HERE/'collections'),image_root=str(image_root))
    loader=build_dataloader(paths_cfg,tp,cfg['augmentation_params'],PHASE,cfg['paths']['mapping_path'],False)
    indices=list(range(len(ids0)))
    assert loader.batch_size==8 and [row[0] for row in loader.dataset.lst]==ids0.tolist()
    OUT.mkdir(exist_ok=False)
    save('started.json',dict(training=False,records=len(ids0),source_hashes=READ))
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
'''+body+'''    save('completed.json',dict(state='COMPLETE_EXTERNAL_FROZEN_EXPORT',outputs=results,
        all_frozen=all(statechecks.values()),old_EI_Test_opened=False,training_updates=0,
        elapsed_seconds=time.monotonic()-START,gpu=torch.cuda.get_device_name(0),
        peak_allocated_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('topcon_root',type=lambda arg:Path(arg).resolve())
    main(parser.parse_args().topcon_root)
'''
compile(src,'export_external.py','exec')
with (H/'export_external.py').open('x',encoding='utf-8') as f:f.write(src)
print(hashlib.sha256(original.read_bytes()).hexdigest())