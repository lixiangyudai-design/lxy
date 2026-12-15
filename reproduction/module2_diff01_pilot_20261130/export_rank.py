"""Export only necessary dual-OCT ranking-adapter outputs in original order."""
from pathlib import Path
import os
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REP=HERE.parent
M1=REP/'msra_extra_oct_selector_formal_20261128'
sys.path.insert(0,str(M1))
import export_frozen as old
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

@torch.inference_mode()
def main():
    start=time.monotonic()
    protocol=old.read(HERE/'protocol.json')
    assert protocol['test_read'] is False
    p=old.read(M1/'test_protocol.json',protocol['input_sha256s']['module1_protocol'])
    for rel,h in p['code_SHA256'].items():
        old.pin(ROOT/rel,h)
    assert os.environ['EI_USE_SDPA']=='1' and torch.cuda.is_bf16_supported()
    source=old.read(old.I/'protocol.json')
    cfg=old.read(source['configuration'])
    ref=old.read(source['resume_reference'])
    old.pin(ref['base_checkpoint'],p['base_checkpoint_SHA256'])
    base_file=old.pin(ref['current_adapter_reference']['path'],p['adapter_SHA256'])
    rank_file=old.pin(REP/'msra_oct_pairwise_matched_20261128_bf16/CE_SUPCON/endpoint147_adapter.pt',p['rank_adapter_SHA256'])
    old.pin(Path(cfg['paths']['collection_root'])/'mmc-amd_train/anno.txt',p['annotation_SHA256']['train'])
    cache=REP/'ei_current_three_module_ablation_sdpa_fixed_20261116/MSRA_ON_train610.npz'
    digest=p['historical_input_SHA256']['ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download/MSRA_ON_train610.npz']
    with np.load(old.pin(cache,digest),allow_pickle=False) as f:
        data={k:f[k] for k in ('ids','labels','counts','offsets','single_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits')}
    selected={int(x['train_index']):x['id'] for x in protocol['rank_pending']}
    assert len(selected)==9
    assert all(data['ids'][i]==rid and data['counts'][i]==2 for i,rid in selected.items())
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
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
    base,rank=(torch.load(x,map_location='cpu',weights_only=True) for x in (base_file,rank_file))
    assert base['base_checkpoint_sha256']==rank['base_checkpoint_sha256']==p['base_checkpoint_SHA256']
    assert rank['arm']=='CE_RANK'
    model.smsa_adapters.load_state_dict(base['adapter_state'],strict=True)
    initial=old.state(model)
    assert initial==source['original_model_state']
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
    first={}
    for i,(rid,label) in enumerate(loader.dataset.lst):
        first.setdefault(rid,i)
    assert len(first)==len(data['ids'])==610 and set(first)==set(data['ids'])
    assert loader.batch_size==8
    rows=[i for b in sorted({i//8 for i in selected}) for i in range(b*8,min((b+1)*8,610))]
    loader_subset=DataLoader(Subset(loader.dataset,[first[str(data['ids'][i])] for i in rows]),batch_size=8,shuffle=False,num_workers=0)
    mapping=old.read(cfg['paths']['mapping_path'])
    assert mapping==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    for rid,k in first.items():
        pos=int(np.flatnonzero(data['ids']==rid)[0])
        assert mapping[loader.dataset.lst[k][1]]==data['labels'][pos]
    modes=('base','rank')
    output={x:[] for x in ('indices','ids','single','f','mean_oct','g','slice_scores')}
    for mode in modes:
        model.smsa_adapters.load_state_dict((base if mode=='base' else rank)['adapter_state'],strict=True)
        before=old.state(model)
        engine=old.ReplayEngine(model,None)
        cursor=0
        try:
            for ids,xs,y in loader_subset:
                ix=rows[cursor:cursor+len(ids)]
                cursor+=len(ids)
                assert list(ids)==data['ids'][ix].tolist()
                assert np.array_equal(y.numpy(),data['labels'][ix])
                paths,candidates,_ = engine.capture(loader,ids,xs)
                first_view=paths[0]
                pooled=torch.stack([torch.stack([paths[k]['clsO'][j] for k in range(len(bag))]).mean(0)
                                    for j,bag in enumerate(candidates)])
                mean=engine.pooled(first_view['clsF'],pooled,first_view['normF'],first_view['normO'])
                single=engine.pooled(first_view['clsF'],first_view['clsO'],first_view['normF'],first_view['normO'])['mean']
                x={k:v.float().contiguous().cuda() for k,v in xs.items()}
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    direct=model(x)[0]
                assert torch.equal(single,direct)
                for j,i in enumerate(ix):
                    if i not in selected:
                        continue
                    assert len(candidates[j])==2
                    z=torch.stack([paths[k]['scoreO'][j] for k in range(2)]).float().cpu().numpy()
                    local=dict(single=single[j],f=mean['CFP'][j],mean_oct=mean['OCT'][j],g=mean['route'][j])
                    local={k:v.float().cpu().numpy() for k,v in local.items()}
                    if mode=='base':
                        lo,hi=data['offsets'][i:i+2]
                        for field,key in [('single','single_logits'),('f','CFP_logits'),('mean_oct','OCT_mean_logits'),('g','route')]:
                            assert np.array_equal(local[field],data[key][i]),(i,field)
                        assert np.array_equal(z,data['native_per_view_OCT_logits'][lo:hi]),i
                    else:
                        output['indices'].append(i)
                        output['ids'].append(ids[j])
                        output['slice_scores'].append(z)
                        for key,array in local.items():
                            output[key].append(array)
        finally:
            engine.close()
        assert cursor==len(rows)
        assert old.state(model)==before
    assert output['indices']==sorted(selected)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not m.training for m in model.modules())
    model.smsa_adapters.load_state_dict(base['adapter_state'],strict=True)
    assert old.state(model)==initial
    assert all(old.sha(path)==h for path,h in old.READ.items())
    file=HERE/'rank_dual_train.npz'
    with file.open('xb') as f:
        np.savez_compressed(f,**{k:np.asarray(v) for k,v in output.items()})
    old.HERE=HERE
    old.save('completed.json',dict(rank_records=len(selected),ids=output['ids'],records_in_original_batches=len(rows),
         baseline_bitwise_replay=True,source_model_intact=True,n_optimizer_updates=0,test_read=False,
         output_SHA256=old.sha(file),source_sha256=old.READ,elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':
    try:
        main()
    except Exception:
        import traceback
        old.HERE=HERE
        old.save('failure.json',dict(traceback=traceback.format_exc()))
        raise

