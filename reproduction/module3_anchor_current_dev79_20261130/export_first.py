"""Frozen current-checkpoint verification and export on development batches only."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M1 = HERE.parent/'msra_extra_oct_selector_formal_20261128'
sys.path[:0] = [str(ROOT),str(M1)]


def save(name, value):
    with (HERE/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2)


def main():
    import numpy as np
    import torch
    from torch.utils.data._utils.collate import default_collate
    from data import build_dataloader
    from reproduce import seed_all
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    import export_frozen as u

    begin = time.monotonic()
    p = u.read(HERE/'protocol.json')
    plan = u.read(M1/'test_protocol.json',p['module1_protocol_SHA256'])
    assert plan['base_checkpoint_SHA256']==p['checkpoint_SHA256']
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ['EI_USE_SDPA']=='1'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed_all(0)
    for file,key in plan['code_SHA256'].items():
        u.pin(ROOT/file,key)
    source = u.read(u.I/'protocol.json')
    cfg = u.read(source['configuration'])
    ref = u.read(source['resume_reference'])
    u.pin(ref['base_checkpoint'],p['checkpoint_SHA256'])
    base = u.pin(ref['current_adapter_reference']['path'],plan['adapter_SHA256'])
    with np.load(u.pin(HERE/'development_reference.npz',p['development_reference_SHA256']),allow_pickle=False) as f:
        reference = {key:f[key] for key in ('ids','labels','plain_single')}
    roster = u.annotation(Path(cfg['paths']['collection_root'])/'mmc-amd_val/anno.txt',plan['annotation_SHA256']['val'])
    assert len(roster)==79 and [r for r,_ in roster]==reference['ids'].tolist()
    chosen = {r['record_id'] for r in u.read(HERE/'candidates.json')}
    assert chosen and chosen <= set(reference['ids'])
    os.chdir(ROOT)
    tp = dict(cfg['training_params'],num_workers=0)
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    proc = build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model = proc.model.cuda().eval().requires_grad_(False)
    adapter = torch.load(base,map_location='cpu',weights_only=True)
    assert adapter['base_checkpoint_sha256']==p['checkpoint_SHA256']
    model.smsa_adapters.load_state_dict(adapter['adapter_state'],strict=True)
    frozen=u.state(model)
    assert frozen==source['original_model_state']
    model._smsa_enabled=False
    role='mmc-amd_val'
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],role,cfg['paths']['mapping_path'],False)
    assert loader.batch_size==8
    ids = reference['ids']
    scores = {}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for at in range(0,len(ids),8):
            keys = ids[at:at+8].tolist()
            if chosen.isdisjoint(keys):
                continue
            records,images,y = default_collate([loader.dataset[at+i] for i in range(len(keys))])
            assert list(records)==keys and y.tolist()==reference['labels'][at:at+len(keys)].tolist()
            xs = {k:v.float().contiguous().cuda() for k,v in images.items()}
            value, first, _, _ = model(xs)
            current=value.float().cpu().numpy()
            archived=reference['plain_single'][at:at+len(keys)]
            assert np.array_equal(current,archived), (at,float(np.abs(current-archived).max()))
            for i,r in enumerate(keys):
                if r in chosen:
                    scores[r]=first[1][i].float().cpu().numpy()
    model._smsa_enabled=True
    assert set(scores)==chosen and u.state(model)==frozen
    assert all(not param.requires_grad and param.grad is None for param in model.parameters())
    assert all(u.sha(path)==h for path,h in u.READ.items())
    output=HERE/'anchor_scores.npz'
    with output.open('xb') as f:
        np.savez_compressed(f,ids=np.asarray(list(scores)),OCT_first=np.stack(list(scores.values())))
    save('completed.json',dict(records=len(scores),original_logits_exact=True,formal_test_read=False,training_updates=0,
                               output_SHA256=u.sha(output),source_SHA256=u.READ,state_SHA256=frozen,
                               seconds=time.monotonic()-begin))


if __name__=='__main__':
    try:
        main()
    except Exception:
        save('failure.json',dict(traceback=traceback.format_exc()))
        raise
