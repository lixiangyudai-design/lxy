"""Run one frozen export for the original full MMC-AMD development roster."""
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
    before_fit = read(PRIOR/'precheck.json')
    complete = read(PRIOR/'backbone_completed.json')
    training = read(PRIOR/'training_completed.json')
    plan = read(HERE/'dev_export_protocol.json')
    assert plan['status']=='SEALED_BEFORE_FORWARDS' and plan['no_fit']
    assert plan['cohort_order']==['mmc-amd_val'] and not plan['original_formal_test_in_scope']
    p = plan['frozen_ancestors']
    assert before_fit['sources']['EI']['checkpoint_sha256']==p['ei_checkpoint_sha256']
    assert training['adapter_checkpoint_SHA256']==p['adapter_checkpoint_sha256']
    assert complete['frozen_export_SHA256']==p['frozen_model_state_sha256']
    assert before_fit['source_split_SHA256']==p['split_sha256']
    for stage in ('CFP','OCT','EI'):
        stage_receipt = read(CHAIN/f'stages/{stage}/completed.json')
        assert stage_receipt['unique_seen']==390 and not stage_receipt['development_seen'] and not stage_receipt['Test']
    cp = checkpoint('EI')
    adapter = PRIOR/'msra_adapter_step0147.pt'
    assert sha(cp)==before_fit['sources']['EI']['checkpoint_sha256']
    assert sha(adapter)==training['adapter_checkpoint_SHA256']
    lock = read(CHAIN/'execution_lock.json')
    for source,digest in lock['source_SHA256'].items():
        assert sha(ROOT/source)==digest, source
    assert all(sha(HELPERS/name)==digest for name,digest in before_fit['helper_SHA256'].items())
    assert sha(REPRO/'smsa_patch_adapter.py')==before_fit['adapter_source_SHA256']
    assert sha(CHAIN/'split_execution.json')==before_fit['source_split_SHA256']

    seed()
    cfg = config('EI',read(CHAIN/'runtime_verified.json'))
    cfg['paths']['collection_root']=str(HERE/'collections')
    tp = cfg['training_params']
    tp['num_workers'] = 0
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
        for role in plan['cohort_order']:
            spec = plan['roles'][role]
            n = spec['N']
            annotation = HERE/spec['path']
            assert sha(annotation)==spec['sha256']
            loader = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],role,str(CHAIN/'mapping.json'),False)
            expected_ids = [r for r,y in loader.dataset.lst]
            allowed = set(expected_ids)
            assert len(allowed)==n==len(expected_ids)
            arrays = dict(ids=[],labels=[],maps=[],slice_scores=[],counts=[],offsets=[0],f=[],o=[],g=[],base=[],EI=[],EI_MSRA=[])
            with torch.inference_mode(),controlled_readout(model) as ctx:
                for ids,xs,y in loader:
                    x = {k:v.float().contiguous().cuda() for k,v in xs.items()}
                    if not arrays['ids']:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            direct = model(x)
                    model._smsa_enabled=False
                    plain,_,_ = frozen_forward(model,x,ctx)
                    model._smsa_enabled=True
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
                    for key,value in dict(f=mean[2][0],o=oct_scores,g=mean[3],base=scores,EI=plain[0],EI_MSRA=first[0]).items():
                        arrays[key].extend(value.float().cpu().numpy())
                    arrays['ids'].extend(ids);arrays['labels'].extend(y.tolist())
                    for bag,z in zip(map_bags,score_bags):
                        assert len(bag)==len(z)
                        arrays['maps'].extend(bag)
                        arrays['slice_scores'].extend(torch.stack(z).cpu().numpy())
                        arrays['counts'].append(len(bag));arrays['offsets'].append(arrays['offsets'][-1]+len(bag))
                    if len(arrays['ids'])%80==0:
                        emit(dict(role=role,done=len(arrays['ids']),seconds=time.monotonic()-start))
            result = {k:np.asarray(v) for k,v in arrays.items()}
            assert arrays['ids']==expected_ids
            mapping=read(CHAIN/'mapping.json')
            assert result['labels'].tolist()==[mapping[label] for rid,label in loader.dataset.lst]
            assert all(result[k].shape==(n,4) and np.isfinite(result[k]).all() for k in ('EI','EI_MSRA'))
            assert all(result[k].shape==(n,4) and np.isfinite(result[k]).all() for k in ('f','o','base'))
            assert result['g'].shape==(n,2) and np.isfinite(result['g']).all()
            assert result['maps'].shape==(arrays['offsets'][-1],height,width)
            assert np.isfinite(result['maps']).all()
            out = HERE/f'{role}_responses.npz'
            with out.open('xb') as f:
                np.savez_compressed(f,**result)
            exports[role] = dict(path=out.name,sha256=sha(out),annotation_SHA256=sha(annotation),
                                 records=n,slices=len(result['maps']))
            emit(dict(role=role,complete=True,records=n,seconds=time.monotonic()-start))
    finally:
        handle.remove()

    assert state_hash(model)==before
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not m.training for m in model.modules())
    assert sha(cp)==before_fit['sources']['EI']['checkpoint_sha256']
    assert sha(adapter)==training['adapter_checkpoint_SHA256']
    write('dev_export_complete.json',dict(state='COMPLETE',exports=exports,grid=[height,width],norm_tokens=1030,channels=768,
          baseline_replay='live unhooked vs hooked first batch exact; same frozen chain; single-view identity verified',frozen_state_SHA256=before,
          protocol_SHA256=sha(HERE/'dev_export_protocol.json'),checkpoint_sha256=sha(cp),adapter_sha256=sha(adapter),
          seconds=time.monotonic()-start,authorized_test_read=False,roles_read=plan['cohort_order'],optimizer_updates=0))
    emit(dict(complete=True,seconds=time.monotonic()-start))


if __name__=='__main__':
    try:
        export()
    except Exception:
        write('dev_export_failure.json',dict(traceback=traceback.format_exc()))
        raise

