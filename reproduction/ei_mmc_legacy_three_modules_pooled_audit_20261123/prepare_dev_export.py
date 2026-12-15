"""Fixed 79 validation export using the exact old eight-arm evaluator trunk."""
from pathlib import Path
H=Path(__file__).resolve().parent
prev=H.parent/'ei_legacy_three_module_topcon_external_20261123'/'export_external.py'
s=prev.read_text(encoding='utf-8')
s=s.replace("def main(image_root):","def main():")
s=s.replace("PHASE='topcon_external';phase=PHASE;OUT=HERE/'frozen_upstream'","PHASE='mmc-amd_val';phase=PHASE;OUT=HERE/'frozen_upstream'")
s=s.replace("plan=rj(HERE/'external_protocol.json')","plan=rj(HERE/'protocol.json')")
a=s.index("    for n in ('source_pins.json'")
b=s.index("    assert pins['base_checkpoint_SHA256']",a)
s=s[:a]+s[b:]
a=s.index("    q=HERE/'collections/topcon_external/anno.txt'")
b=s.index("    active=subprocess.check_output",a)
s=s[:a]+"""    q=Path(cfg['paths']['collection_root'])/PHASE/'anno.txt'
    assert sha(q)==plan['dev79_SHA256'];pairs=records(q)
    ids0=np.asarray([x[0] for x in pairs]);labels0=np.asarray([mapping[x[1]] for x in pairs],dtype=np.int64)
    assert len(set(ids0))==len(ids0)==79
"""+s[b:]
a=s.index("    paths_cfg=cfg['paths']")
b=s.index("    indices=list",a)
s=s[:a]+"""    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],PHASE,cfg['paths']['mapping_path'],False)
"""+s[b:]
s=s[:s.index("if __name__=='__main__':")]+"""if __name__=='__main__':main()
"""
s=s.replace("COMPLETE_EXTERNAL_FROZEN_EXPORT","COMPLETE_DEV79_FROZEN_EXPORT")
assert 'topcon_external' not in s and 'mmc-amd_test' not in s
compile(s,'export_dev79.py','exec')
with (H/'export_dev79.py').open('x',encoding='utf-8') as f:f.write(s)