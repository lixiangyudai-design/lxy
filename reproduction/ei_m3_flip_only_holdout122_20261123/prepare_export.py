"""Create a 122-only copy of the exact previously audited frozen extraction path."""
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
original = HERE.parent/'ei_m3_spatial_evidence_matched_20261123/extract.py'
assert hashlib.sha256(original.read_bytes()).hexdigest()=='1ff7b404527be33a4900d75268a92a1c50f265db6eaa598c8ba37f655807e2f2'
source = original.read_text(encoding='utf8')


def replace(old,new):
    global source
    assert source.count(old)==1,old
    source=source.replace(old,new)


replace('"""Export compact OCT PCV-wet Patch response maps from the same frozen chain."""',
        '"""Export 122-only compact OCT PCV-wet responses and same-chain baseline logits."""')
replace("    cp = checkpoint('EI')", """    p = read(HERE/'protocol.json')['frozen_ancestors']
    assert before_fit['sources']['EI']['checkpoint_sha256']==p['ei_checkpoint_sha256']
    assert training['adapter_checkpoint_SHA256']==p['adapter_checkpoint_sha256']
    assert complete['frozen_export_SHA256']==p['frozen_model_state_sha256']
    assert before_fit['source_split_SHA256']==p['split_sha256']
    for stage in ('CFP','OCT','EI'):
        stage_receipt = read(CHAIN/f'stages/{stage}/completed.json')
        assert stage_receipt['unique_seen']==390 and not stage_receipt['development_seen'] and not stage_receipt['Test']
    cp = checkpoint('EI')""")
a = source.index("        for role,filename,n in ")
b = source.index("            with torch.inference_mode(),controlled_readout(model) as ctx:",a)
old = source[a:b]
replace(old, """        for role,n in [('development122',122)]:
            split = read(CHAIN/'split_execution.json')
            assert len(split['development_ids'])==n
            allowed = set(split['development_ids'])
            assert len(allowed)==n and not (allowed & set(split['upstream_ids']+split['calibration_ids']+split['quarantine_ids']))
            annotation = CHAIN/f'collections/{role}/anno.txt'
            assert sha(annotation)==p['holdout_annotation_sha256']==lock['payload_SHA256'][f'collections/{role}/anno.txt']
            loader = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],role,str(CHAIN/'mapping.json'),False)
            assert [pair[0] for pair in loader.dataset.lst]==split['development_ids']
            arrays = dict(ids=[],labels=[],maps=[],slice_scores=[],counts=[],offsets=[0],f=[],o=[],g=[],base=[])
""")
replace("                    first,first_cls,prompts = frozen_forward(model,x,ctx)", """                    if not arrays['ids']:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            direct = model(x)
                    first,first_cls,prompts = frozen_forward(model,x,ctx)
                    if not arrays['ids']:
                        assert torch.equal(direct[0],first[0]) and torch.equal(direct[3],first[3])
                        assert all(torch.equal(direct[2][key],first[2][key]) for key in (0,1))""")
a = source.index("                    seen = len(arrays['ids'])")
b = source.index("                    arrays['ids'].extend(ids)",a)
replace(source[a:b],"""                    assert set(ids)<=allowed
                    for i,plist in enumerate(paths):
                        if len(plist)==1:
                            assert torch.equal(mean[0][i],first[0][i])
                            assert torch.equal(oct_scores[i],mean[2][1][i].float())
                    for key,value in dict(f=mean[2][0],o=oct_scores,g=mean[3],base=scores).items():
                        arrays[key].extend(value.float().cpu().numpy())
""")
replace("            assert len(arrays['ids'])==n", """            assert arrays['ids']==split['development_ids']
            assert np.bincount(result['labels'],minlength=4).tolist()==[31,4,29,58]
            assert all(result[k].shape==(n,4) and np.isfinite(result[k]).all() for k in ('f','o','base'))
            assert result['g'].shape==(n,2) and np.isfinite(result['g']).all()""")
replace("baseline_sha256=sha(prior)", "annotation_SHA256=sha(annotation)")
replace("baseline_replay='all arrays exactly equal for both roles'", "baseline_replay='live unhooked vs hooked first batch exact; same frozen chain; single-view identity verified'")
with (HERE/'extract.py').open('x',encoding='utf8',newline='\n') as stream:
    stream.write(source)
compile(source,str(HERE/'extract.py'),'exec')

