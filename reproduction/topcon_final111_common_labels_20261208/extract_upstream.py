"""Export three fixed EI paths on the locked TOPCON paired common-class panel."""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE/'code'
R=ROOT/'reproduction'
M1=R/'msra_extra_oct_selector_formal_20261128'
OLD=R/'ei_legacy_three_module_topcon_external_20261123'
sys.path[:0]=[str(ROOT),str(M1)]
os.chdir(ROOT)
import export_frozen as archived
from cache_engine import ReplayEngine
from integration_helpers import controlled_readout, frozen_forward
from frozen_selector import select
from data import build_dataloader
from reproduction.msra_scale_condition_control_20261031.model_control import build_control
from reproduce import seed_all


def gather(model, loader, mode):
    ids, labels, offsets = [], [], [0]
    columns = {k:[] for k in ('single','f','mean_oct','g','slice_scores')}
    regions = []
    engine = archived.ReplayEngine(model,None)
    try:
        for records, tensors, truth in loader:
            rows,paths,_ = engine.capture(loader,records,tensors)
            first = rows[0]
            x = {k:v.float().contiguous().cuda() for k,v in tensors.items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                direct = model(x)[0]
            pooled_single = engine.pooled(first['clsF'],first['clsO'],first['normF'],first['normO'])['mean']
            assert torch.equal(direct,pooled_single),mode
            columns['single'].extend(direct.float().cpu().numpy())
            pooled = torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(bag))]).mean(0)
                                  for j,bag in enumerate(paths)])
            with controlled_readout(model) as ctx:
                result, cls, _ = frozen_forward(model,x,ctx,pooled=pooled)
            assert torch.equal(cls['0'],first['clsF']) and torch.equal(cls['1'],pooled)
            for key,value in [('f',result[2][0]),('mean_oct',result[2][1]),('g',result[3])]:
                columns[key].extend(value.float().cpu().numpy())
            region_maps = [archived.regions(row['normO']).cpu().numpy() for row in rows] if mode=='base' else []
            for j,bag in enumerate(paths):
                count=len(bag)
                for k in range(count):
                    columns['slice_scores'].append(rows[k]['scoreO'][j].float().cpu().numpy())
                    if mode=='base':
                        regions.append(region_maps[k][j])
                offsets.append(offsets[-1]+count)
                if count==1:
                    assert torch.equal(result[2][1][j],first['scoreO'][j])
                    assert torch.equal(result[0][j],direct[j])
            ids.extend(records)
            labels.extend(truth.tolist())
    finally:
        engine.close()
    data={k:np.asarray(v) for k,v in columns.items()}
    data.update(ids=np.asarray(ids),labels=np.asarray(labels),offsets=np.asarray(offsets),counts=np.diff(offsets))
    if mode=='base':
        data['regions']=np.asarray(regions)
    assert len(set(ids))==len(ids) and len(data['slice_scores'])==offsets[-1]
    assert all(np.isfinite(v).all() for k,v in data.items() if k!='ids')
    return data



def digest(file):
    with Path(file).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def pinned(path, expected):
    if digest(path)!=expected:
        raise ValueError(f'Pinned source changed: {path}')
    return path


@torch.inference_mode()
def run():
    p=json.loads((HERE/'protocol.json').read_text(encoding='utf-8-sig'))
    for name,sha in p['code_SHA256'].items():
        pinned(ROOT/name,sha)
    annotation=pinned(OLD/'collections/topcon_external/anno.txt',p['annotation_SHA256'])
    cohort=json.loads(pinned(OLD/'cohort.json',p['cohort_SHA256']).read_text())
    manifest=json.loads(pinned(OLD/'image_manifest.json',p['manifest_SHA256']).read_text())
    root=(OLD/'images').resolve(strict=True)
    assert {path for row in cohort for path in [row['cfp'],*row['oct']]}==set(manifest)
    for path,meta in manifest.items():
        f=(root/path).resolve(strict=True)
        assert f.is_relative_to(root) and f.stat().st_size==meta['bytes']
        pinned(f,meta['SHA256'])
    pairs=[line.rsplit('\t',1) for line in annotation.read_text().splitlines() if line.strip()]
    assert len(pairs)==len(cohort)==p['sample_n']
    ids=[r['cfp']+','+' '.join(r['oct']) for r in cohort]
    assert ids==[r[0] for r in pairs] and [r['truth'] for r in cohort]==[r[1] for r in pairs]
    y=np.asarray([p['label_order'].index(row['truth']) for row in cohort])
    assert set(y)==set(p['metric_classes'])
    source=archived.read(archived.I/'protocol.json')
    cfg=archived.read(source['configuration'])
    ref=archived.read(source['resume_reference'])
    pinned(ref['base_checkpoint'],p['base_checkpoint_SHA256'])
    adapter=pinned(ref['current_adapter_reference']['path'],p['adapter_SHA256'])
    rank=pinned(R/'msra_oct_pairwise_matched_20261128_bf16/CE_SUPCON/endpoint147_adapter.pt',p['rank_adapter_SHA256'])
    states={name:torch.load(path,map_location='cpu',weights_only=True) for name,path in [('base',adapter),('rank',rank)]}
    assert all(state['base_checkpoint_sha256']==p['base_checkpoint_SHA256'] for state in states.values())
    paths=dict(cfg['paths'],collection_root=str(OLD/'collections'),image_root=str(root))
    tp=dict(cfg['training_params'],num_workers=0)
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed_all(0)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ['EI_USE_SDPA']=='1'
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    model.smsa_adapters.load_state_dict(states['base']['adapter_state'],strict=True)
    assert archived.state(model)==source['original_model_state']
    loader=build_dataloader(paths,tp,cfg['augmentation_params'],'topcon_external',paths['mapping_path'],False)
    assert loader.batch_size==8 and [row[0] for row in loader.dataset.lst]==ids
    pack={}
    for mode in ('base','rank','plain'):
        model.smsa_adapters.load_state_dict(states['rank' if mode=='rank' else 'base']['adapter_state'],strict=True)
        model._smsa_enabled=mode!='plain'
        before=archived.state(model)
        payload=gather(model,loader,mode)
        assert archived.state(model)==before
        assert all(not m.training for m in model.modules())
        assert all(not v.requires_grad and v.grad is None for v in model.parameters())
        np.testing.assert_array_equal(payload['ids'],ids)
        np.testing.assert_array_equal(payload['labels'],y)
        for key in ('ids','labels','counts','offsets'):
            value=payload.pop(key)
            if key in pack:
                np.testing.assert_array_equal(value,pack[key])
            else:
                pack[key]=value
        pack.update({mode+'_'+k:v for k,v in payload.items()})
        print(f'{mode}: {len(ids)} examinations, {pack["offsets"][-1]} OCT slices',flush=True)
    assert int(pack['offsets'][-1])==p['oct_n']
    with np.load(pinned(M1/'coefficients.npz',p['selector_sha']),allow_pickle=False) as f:
        fused,eligible,switched,_=select(dict(f),pack['base_single'],pack['rank_single'],pack['base_slice_scores'],
                                         pack['base_regions'],pack['counts'],pack['offsets'])
    pack.update(m1_single=fused,m1_eligible=eligible,m1_switched=switched)
    target=HERE/'upstream.npz'
    with target.open('xb') as f:
        np.savez_compressed(f,**pack)
    with (HERE/'upstream_receipt.json').open('x') as f:
        json.dump(dict(SHA256=digest(target), protocol_SHA256=digest(HERE/'protocol.json'), frozen=True,
                       exams=len(ids),slices=int(pack['offsets'][-1]),switches=int(switched.sum())),f,indent=2)


if __name__=='__main__':
    run()