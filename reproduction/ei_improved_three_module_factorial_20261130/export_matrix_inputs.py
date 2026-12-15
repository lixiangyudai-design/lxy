"""Export the native frozen EI, MSRA and rank paths on both official rosters."""
from pathlib import Path
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = HERE.parent
M1 = REPRO/'msra_extra_oct_selector_formal_20261128'
sys.path.insert(0,str(M1))
import export_frozen as archived
import numpy as np
import torch
from integration_helpers import controlled_readout, frozen_forward

def gather(model, loader, mode):
    ids, labels, offsets = [], [], [0]
    columns = {k:[] for k in ('single','f','mean_oct','g','slice_scores','maps')}
    regions = []
    engine = archived.ReplayEngine(model,None)
    head = model.second_backbones['1'].fc
    axis = head.weight[2].float()-head.weight[3].float()
    bias = head.bias[2].float()-head.bias[3].float()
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
            maps,region_maps = [],[]
            for row in rows:
                norm=row['normO']
                assert norm.shape[1:]==(1030,768)
                maps.append((norm[:,5:1029].float() @ axis + bias).reshape(-1,32,32).cpu().numpy())
                if mode=='base':
                    region_maps.append(archived.regions(norm).cpu().numpy())
            for j,bag in enumerate(paths):
                count=len(bag)
                for k in range(count):
                    columns['slice_scores'].append(rows[k]['scoreO'][j].float().cpu().numpy())
                    columns['maps'].append(maps[k][j])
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
    assert len(set(ids))==79 and len(data['maps'])==len(data['slice_scores'])==offsets[-1]
    assert all(np.isfinite(v).all() for k,v in data.items() if k!='ids')
    return data

def export_role(role,model,loader,adapters,coeff,expected):
    pack={}
    reference_ids=None
    for mode in ('base','rank','plain'):
        model.smsa_adapters.load_state_dict(adapters['rank' if mode=='rank' else 'base']['adapter_state'],strict=True)
        model._smsa_enabled = mode!='plain'
        before=archived.state(model)
        data=gather(model,loader,mode)
        assert archived.state(model)==before
        if reference_ids is None:
            reference_ids=data['ids']
            pack.update({k:data[k] for k in ('ids','labels','counts','offsets')})
        for k in ('ids','labels','counts','offsets'):
            assert np.array_equal(data.pop(k),pack[k])
        pack.update({mode+'_'+k:v for k,v in data.items()})
        print(f'{role} {mode} complete',flush=True)
    assert reference_ids.tolist()==[i for i,y in expected]
    assert pack['labels'].tolist()==[('no_amd','dry_amd','pcv','wet_amd').index(y) for i,y in expected]
    scored,eligible,switched,_ = archived.select(coeff,pack['base_single'],pack['rank_single'],
        pack['base_slice_scores'],pack['base_regions'],pack['counts'],pack['offsets'])
    pack.update(m1_single=scored,m1_eligible=eligible,m1_switched=switched)
    if role=='development79':
        with np.load(M1/'dev_reference.npz',allow_pickle=False) as ref:
            for key,derived in dict(ids='ids',labels='labels',counts='counts',offsets='offsets',
                    single='base_single',rank='rank_single',per_view='base_slice_scores',
                    OCT_regions='base_regions',selector='m1_single',eligible='m1_eligible',switched='m1_switched').items():
                assert np.array_equal(ref[key],pack[derived]),key
    out=HERE/(role+'.npz')
    with out.open('xb') as file:
        np.savez_compressed(file,**pack)
    return dict(N=79,slices=int(pack['offsets'][-1]),m1_switched=int(switched.sum()),SHA256=archived.sha(out))

@torch.inference_mode()
def run():
    started=time.monotonic()
    p=archived.read(HERE/'matrix_protocol.json')
    plan=archived.read(M1/'test_protocol.json',p['module1_protocol_SHA256'])
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for name,digest in plan['inputs_SHA256'].items():
        archived.pin(M1/name,digest)
    for file,digest in plan['code_SHA256'].items():
        archived.pin(ROOT/file,digest)
    source=archived.read(archived.I/'protocol.json')
    cfg=archived.read(source['configuration'])
    ref=archived.read(source['resume_reference'])
    archived.pin(ref['base_checkpoint'],plan['base_checkpoint_SHA256'])
    base=archived.pin(ref['current_adapter_reference']['path'],plan['adapter_SHA256'])
    rank=archived.pin(REPRO/'msra_oct_pairwise_matched_20261128_bf16/CE_SUPCON/endpoint147_adapter.pt',
                      plan['rank_adapter_SHA256'])
    adapters={key:torch.load(f,map_location='cpu',weights_only=True) for key,f in [('base',base),('rank',rank)]}
    assert all(a['base_checkpoint_sha256']==plan['base_checkpoint_SHA256'] for a in adapters.values())
    assert adapters['rank']['arm']=='CE_RANK'
    assert archived.read(cfg['paths']['mapping_path'])==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    os.chdir(ROOT)
    seed_all(0)
    tp=dict(cfg['training_params'],num_workers=0)
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    model.smsa_adapters.load_state_dict(adapters['base']['adapter_state'],strict=True)
    assert archived.state(model)==source['original_model_state']
    with np.load(M1/'coefficients.npz',allow_pickle=False) as f:
        coeff=dict(f)
    data_root=Path(cfg['paths']['collection_root'])
    train=archived.annotation(data_root/'mmc-amd_train/anno.txt',plan['annotation_SHA256']['train'])
    development=archived.annotation(data_root/'mmc-amd_val/anno.txt',plan['annotation_SHA256']['val'])
    exports={}
    for role,collection,key in [('development79','mmc-amd_val','val'),('formal_test79','mmc-amd_test','test')]:
        rows=archived.annotation(data_root/collection/'anno.txt',plan['annotation_SHA256'][key])
        assert not archived.pathset(rows)&archived.pathset(train)
        if key=='test':
            assert not archived.pathset(rows)&archived.pathset(development)
        loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],collection,cfg['paths']['mapping_path'],False)
        assert loader.batch_size==8
        exports[role]=export_role(role,model,loader,adapters,coeff,rows)
    model._smsa_enabled=True
    assert archived.state(model)==source['original_model_state']
    assert all(not v.requires_grad and v.grad is None for v in model.parameters())
    assert all(not m.training for m in model.modules())
    assert all(archived.sha(f)==h for f,h in archived.READ.items())
    archived.HERE=HERE
    archived.save('completed.json',dict(exports=exports,source_SHA256=archived.READ,
         seconds=time.monotonic()-started,device=torch.cuda.get_device_name(),peak_allocated=torch.cuda.max_memory_allocated(),
         optimizer_updates=0,model_state_unchanged=True,dev_module1_exact=True))

if __name__=='__main__':
    try:
        run()
    except Exception:
        import traceback
        archived.HERE=HERE
        archived.save('failure.json',dict(traceback=traceback.format_exc()))
        raise

