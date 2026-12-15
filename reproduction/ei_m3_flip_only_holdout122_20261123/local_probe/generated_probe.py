"""Export 122-only compact OCT PCV-wet responses and same-chain baseline logits."""
from pathlib import Path
import json
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = HERE.parent
CHAIN = REPRO/'ei_correction_calibration_protocol_20261118'
PRIOR = REPRO/'ei_m3_calibration97_pair_build_20261123'
HELPERS = REPRO/'ei_dsmil_patch_interface_20261108'
for directory in (CHAIN,HELPERS):
    sys.path.insert(0,str(directory))
from run_chain import config, checkpoint, emit, read, seed, sha, state_hash


def write(name,obj):
    with (HERE/name).open('x',encoding='utf8') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)


def export():
    import numpy as np
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from integration_helpers import controlled_readout, frozen_forward
    from median_readout import CenteredMedianEvidence
    from nets import build_model
    from reproduction.smsa_patch_adapter import attach_smsa_adapters

    start = time.monotonic()
    before_fit = read(PRIOR/'server_results/precheck.json')
    complete = read(PRIOR/'server_results/backbone_completed.json')
    training = read(PRIOR/'server_results/training_completed.json')
    p = read(HERE/'protocol.json')['frozen_ancestors']
    assert before_fit['sources']['EI']['checkpoint_sha256']==p['ei_checkpoint_sha256']
    assert training['adapter_checkpoint_SHA256']==p['adapter_checkpoint_sha256']
    assert complete['frozen_export_SHA256']==p['frozen_model_state_sha256']
    assert before_fit['source_split_SHA256']==p['split_sha256']
    for stage in ('CFP','OCT','EI'):
        stage_receipt = read(CHAIN/f'verified_download/stages/{stage}/completed.json')
        assert sha(CHAIN/f'verified_download/checkpoints/{stage}/runs_0/best_model.pkl')==stage_receipt['checkpoint_SHA256']
        assert stage_receipt['unique_seen']==390 and not stage_receipt['development_seen'] and not stage_receipt['Test']
    cp = CHAIN/'verified_download/checkpoints/EI/runs_0/best_model.pkl'
    adapter = PRIOR/'server_results/msra_adapter_step0147.pt'
    assert sha(cp)==before_fit['sources']['EI']['checkpoint_sha256']
    assert sha(adapter)==training['adapter_checkpoint_SHA256']
    lock = read(CHAIN/'execution_lock.json')
    for source,digest in lock['source_SHA256'].items():
        assert sha(ROOT/source)==digest, source
    assert all(sha(HELPERS/name)==digest for name,digest in before_fit['helper_SHA256'].items())
    assert sha(REPRO/'smsa_patch_adapter.py')==before_fit['adapter_source_SHA256']
    assert sha(CHAIN/'split_execution.json')==before_fit['source_split_SHA256']

    seed()
    cfg = config('EI',{'image_root':'D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData'})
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
        str(CHAIN/f'verified_download/checkpoints/{s}') for s in ('CFP','OCT')]
    tp = cfg['training_params']
    tp['num_workers'] = 0
    tp['dinov2_b_ckpt']=str(ROOT/'weights/dinov2_vitb14_reg4_pretrain.pth')
    base = build_model(tp['net'],tp,False,'mmc',0)
    base.load_model(str(cp))
    model = attach_smsa_adapters(base.model)
    adapter_state = torch.load(adapter,map_location='cpu',weights_only=True)
    missing,unexpected = model.load_state_dict(adapter_state,strict=False)
    assert not unexpected and all(not n.startswith('smsa_adapters.') for n in missing)
    assert set(adapter_state)=={n for n in model.state_dict() if n.startswith('smsa_adapters.')}
    model.cuda().eval().requires_grad_(False)
    before = state_hash(model)
    assert before==complete['frozen_export_SHA256']
    corrector = CenteredMedianEvidence().eval().cuda()
    oct_backbone = model.second_backbones['1'].backbone
    patch_size = oct_backbone.patch_embed.patch_size
    patch_size = (patch_size,patch_size) if isinstance(patch_size,int) else patch_size
    assert tuple(patch_size)==(14,14)
    assert tp['img_size']==448
    height,width = (448//s for s in patch_size)
    prefix = 1+oct_backbone.num_register_tokens
    assert prefix==5 and (height,width)==(32,32)
    head = model.second_backbones['1'].fc
    assert head.weight.shape==(4,768)
    assert read(CHAIN/'mapping.json')==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    axis = head.weight[2].float()-head.weight[3].float()
    bias = head.bias[2].float()-head.bias[3].float()
    capture = {}
    def tap(module,args,out):
        with torch.autocast('cuda',enabled=False):
            assert out.ndim==3 and out.shape[1:]==(prefix+height*width+1,768)
            response = out[:,prefix:prefix+height*width].float() @ axis + bias
            capture['map'] = response.reshape(-1,height,width).cpu().numpy().copy()

    handle = oct_backbone.norm.register_forward_hook(tap)
    exports = {}
    try:
        for role,n in [('calibration97',97)]:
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
            arrays = dict(ids=[],labels=[],maps=[],slice_scores=[],counts=[],offsets=[0],f=[],o=[],g=[],base=[])
            with torch.inference_mode(),controlled_readout(model) as ctx:
                for ids,xs,y in loader:
                    x = {k:v.float().contiguous().cuda() for k,v in xs.items()}
                    if not arrays['ids']:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            direct = model(x)
                    first,first_cls,prompts = frozen_forward(model,x,ctx)
                    if not arrays['ids']:
                        assert torch.equal(direct[0],first[0]) and torch.equal(direct[3],first[3])
                        assert all(torch.equal(direct[2][key],first[2][key]) for key in (0,1))
                    paths = [sorted(rid.split(',')[1].split()) for rid in ids]
                    cls_bags = [[first_cls['1'][i].clone()] for i in range(len(ids))]
                    score_bags = [[first[2][1][i].float().clone()] for i in range(len(ids))]
                    map_bags = [[m] for m in capture['map']]
                    for slot in range(1,max(map(len,paths))):
                        views = [loader.dataset.aug_img(read_rgb_image(
                            Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                        view = torch.from_numpy(np.stack(views)).float().contiguous().cuda()
                        assert view.stride()==x[1].stride()
                        extra,cls,prompt = frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                        assert torch.equal(extra[2][0],first[2][0]) and torch.equal(cls['0'],first_cls['0'])
                        assert all(torch.equal(prompt[k],prompts[k]) for k in prompt)
                        for i,pp in enumerate(paths):
                            if slot<len(pp):
                                map_bags[i].append(capture['map'][i])
                                cls_bags[i].append(cls['1'][i].clone())
                                score_bags[i].append(extra[2][1][i].float().clone())
                    pooled = torch.stack([torch.stack(v).mean(0) for v in cls_bags])
                    mean,cls,prompt = frozen_forward(model,x,ctx,pooled=pooled)
                    assert torch.equal(cls['1'],pooled) and torch.equal(cls['0'],first_cls['0'])
                    assert all(torch.equal(prompt[k],prompts[k]) for k in prompt)
                    oct_scores = corrector(mean[2][1],[torch.stack(v) for v in score_bags])
                    scores = (torch.stack((mean[2][0].float(),oct_scores),1)*mean[3].unsqueeze(-1)).sum(1)
                    assert set(ids)<=allowed
                    for i,plist in enumerate(paths):
                        if len(plist)==1:
                            assert torch.equal(mean[0][i],first[0][i])
                            assert torch.equal(oct_scores[i],mean[2][1][i].float())
                    for key,value in dict(f=mean[2][0],o=oct_scores,g=mean[3],base=scores).items():
                        arrays[key].extend(value.float().cpu().numpy())
                    seen=len(arrays['ids'])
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
                    arrays['ids'].extend(ids);arrays['labels'].extend(y.tolist())
                    for bag,z in zip(map_bags,score_bags):
                        assert len(bag)==len(z)
                        arrays['maps'].extend(bag)
                        arrays['slice_scores'].extend(torch.stack(z).cpu().numpy())
                        arrays['counts'].append(len(bag));arrays['offsets'].append(arrays['offsets'][-1]+len(bag))
                    if len(arrays['ids'])%80==0:
                        emit(dict(role=role,done=len(arrays['ids']),seconds=time.monotonic()-start))
            assert len(arrays['ids'])==97
    finally:
        handle.remove()
    assert state_hash(model)==before
    write('local_probe/qualified.json',dict(status='ALL_97_MATCH_EXACT',torch=torch.__version__,
         cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
         holdout_evaluated=False))
