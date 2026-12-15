"""Qualify an already-installed local CUDA runtime without opening holdout images."""
import copy
import json
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.append('D:/python/Lib/site-packages')
import extract as path122


def payload(source):
    def edit(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)

    edit("    before_fit = read(PRIOR/'precheck.json')","    before_fit = read(PRIOR/'server_results/precheck.json')")
    edit("    complete = read(PRIOR/'backbone_completed.json')","    complete = read(PRIOR/'server_results/backbone_completed.json')")
    edit("    training = read(PRIOR/'training_completed.json')","    training = read(PRIOR/'server_results/training_completed.json')")
    edit("    adapter = PRIOR/'msra_adapter_step0147.pt'","    adapter = PRIOR/'server_results/msra_adapter_step0147.pt'")
    edit("    cp = checkpoint('EI')","    cp = CHAIN/'verified_download/checkpoints/EI/runs_0/best_model.pkl'")
    edit("        stage_receipt = read(CHAIN/f'stages/{stage}/completed.json')",
         """        stage_receipt = read(CHAIN/f'verified_download/stages/{stage}/completed.json')
        assert sha(CHAIN/f'verified_download/checkpoints/{stage}/runs_0/best_model.pkl')==stage_receipt['checkpoint_SHA256']""")
    edit("    cfg = config('EI',read(CHAIN/'runtime_verified.json'))",
         """    cfg = config('EI',{'image_root':'D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData'})
    cfg['paths']['collection_root'] = str(CHAIN/'collections')
    originals = []
    for stage in ('CFP','OCT'):
        orig = CHAIN/'configs'/f'{stage}.json'
        assert sha(orig)==lock['payload_SHA256'][f'configs/{stage}.json']
        specification = read(orig)
        specification['training_params']['dinov2_b_ckpt']=str(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')
        out = HERE/'local_probe'/f'{stage}.json'
        with out.open('x',encoding='utf8') as handle:
            json.dump(specification,handle)
        originals.append(str(out))
    assert sha(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')==read(CHAIN/'protocol_locked.json')['foundation_SHA256']
    cfg['training_params']['model_params']['pretrained_configs']=originals
    cfg['training_params']['model_params']['pretrained_ckpts']=[
        str(CHAIN/f'verified_download/checkpoints/{s}') for s in ('CFP','OCT')]""")
    edit("    tp['num_workers'] = 0",
         """    tp['num_workers'] = 0
    tp['dinov2_b_ckpt']=str(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')""")
    role_begin=source.index("        for role,n in [('development122',122)]:")
    ctx_begin=source.index("            arrays = dict(ids=[],labels=[],maps=[],slice_scores=[],counts=[],offsets=[0],f=[],o=[],g=[],base=[])",role_begin)
    source=source[:role_begin]+"""        for role,n in [('calibration97',97)]:
            annotation = CHAIN/f'collections/{role}/anno.txt'
            assert sha(annotation)==lock['payload_SHA256'][f'collections/{role}/anno.txt']
            allowed = set(read(CHAIN/'split_execution.json')['calibration_ids'])
            loader = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],role,str(CHAIN/'mapping.json'),False)
            ref_file=PRIOR/'server_results/calibration97.npz'
            assert sha(ref_file)==complete['exports']['calibration97.npz']
            map_file=REPRO/'ei_m3_spatial_evidence_matched_20261123/server_results/calibration97_responses.npz'
            ref_report=read(REPRO/'ei_m3_spatial_evidence_matched_20261123/server_results/export_complete.json')
            assert sha(map_file)==ref_report['exports']['calibration97']['sha256']
            with np.load(ref_file,allow_pickle=False) as refz, np.load(map_file,allow_pickle=False) as refmap:
                ref={k:refz[k] for k in ('base','f','o','g','ids')}
                ref['maps']=refmap['maps']
                ref['offsets']=refmap['offsets']
"""+source[ctx_begin:]
    mark="                    arrays['ids'].extend(ids);arrays['labels'].extend(y.tolist())"
    edit(mark,"""                    seen=len(arrays['ids'])
                    assert list(ids)==ref['ids'][seen:seen+len(ids)].tolist()
                    differences={}
                    for k, v in dict(f=mean[2][0],o=oct_scores,g=mean[3],base=scores).items():
                        value=v.float().cpu().numpy()
                        base_ref=ref[k][seen:seen+len(ids)]
                        differences[k]=dict(exact=bool(np.array_equal(value,base_ref)),max_abs=float(np.max(np.abs(value-base_ref))))
                    full_maps=np.concatenate(map_bags)
                    expected=ref['maps'][ref['offsets'][seen]:ref['offsets'][seen+len(ids)]]
                    differences['maps']=dict(exact=bool(np.array_equal(full_maps,expected)),max_abs=float(np.max(np.abs(full_maps-expected))))
                    if not all(v['exact'] for v in differences.values()):
                        write('local_probe/first_nonmatching_batch.json',dict(
                            status='DIFFERENT_NUMERIC_BACKEND_STOPPED',batch_start=seen,records=len(ids),
                            cuda=torch.version.cuda,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                            comparison=differences,holdout_evaluated=False))
                        return
                    arrays['ids'].extend(ids);arrays['labels'].extend(y.tolist())""")
    begin=source.index("            result = {k:np.asarray(v) for k,v in arrays.items()}")
    source=source[:begin]+"""            assert len(arrays['ids'])==97
    finally:
        handle.remove()
    assert state_hash(model)==before
    write('local_probe/qualified.json',dict(status='ALL_97_MATCH_EXACT',torch=torch.__version__,
         cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
         holdout_evaluated=False))
"""
    return source


if __name__=='__main__':
    (HERE/'local_probe').mkdir()
    try:
        source=payload((HERE/'extract.py').read_text(encoding='utf8'))
        (HERE/'local_probe'/'generated_probe.py').write_text(source,encoding='utf8')
        environment={'__name__':'portability_probe','__file__':str(HERE/'extract.py')}
        exec(compile(source,str(HERE/'local_probe'/'generated_probe.py'),'exec'),environment)
        environment['export']()
    except Exception:
        path122.write('local_probe/failure.json',dict(traceback=traceback.format_exc(),holdout_evaluated=False))
        raise

