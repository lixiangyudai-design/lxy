"""Score only mapped proposal slices with the locked pre-INT OCT classifier."""
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault('EI_USE_SDPA', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHAIN = ROOT/'reproduction/ei_correction_calibration_protocol_20261118'
sys.path[:0] = [str(ROOT),str(CHAIN)]


def save(name, obj):
    with (HERE/name).open('x',encoding='utf-8') as file:
        json.dump(obj,file,ensure_ascii=False,indent=2)


def main():
    from run_chain import read, sha, seed, config, checkpoint, state_hash
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    import numpy as np
    import torch
    from torch.utils.data._utils.collate import default_collate

    started = time.monotonic()
    p = read(HERE/'protocol.json')
    inputs = {HERE/k: v for k,v in p['input_SHA256'].items()}
    inputs[checkpoint('EI')] = p['checkpoint_SHA256']
    split_path = CHAIN/'split_execution.json'
    inputs[split_path] = p['split_SHA256']
    assert all(sha(q) == h for q,h in inputs.items())
    split = read(split_path)
    stage = read(CHAIN/'stages/EI/completed.json')
    assert stage['checkpoint_SHA256'] == p['checkpoint_SHA256'] and stage['unique_seen'] == 390
    assert not stage['development_seen'] and not stage['calibration_seen'] and not stage['Test']
    lock = read(CHAIN/'execution_lock.json')
    for file in ('nets/ei_fusion.py','nets/base_net.py','data/dataset.py','data/dataloader.py'):
        q = ROOT/file
        inputs[q] = lock['source_SHA256'][file]
        assert sha(q) == inputs[q], file
    with (HERE/'candidate_evidence.csv').open(encoding='utf-8',newline='') as f:
        requests = list(csv.DictReader(f))
    assert len(requests) == len({r['record_id'] for r in requests}) == 15
    assert set(r['role'] for r in requests) == {'calibration97','development122'}
    seed()
    cfg = config('EI', read(CHAIN/'runtime_verified.json'))
    tp = dict(cfg['training_params'], num_workers=0)
    assert tp['batch_size'] == 8
    model = build_model(tp['net'],tp,False,'mmc',0).model
    model.load_state_dict(torch.load(checkpoint('EI'),map_location='cpu',weights_only=True),strict=True)
    model = model.cuda().eval().requires_grad_(False)
    state = state_hash(model)
    assert state == stage['final_state_SHA256']
    oct_first = model.first_backbones['1']
    produced = []
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        pairs = (('calibration97','calibration_ids','anchor97.npz'),('development122','development_ids','anchor122.npz'))
        for role,key,anchor_file in pairs:
            loader = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],role,str(CHAIN/'mapping.json'),False)
            roster = split[key]
            assert [r for r,_ in loader.dataset.lst] == roster
            assert not set(roster) & set(split['upstream_ids'])
            with np.load(HERE/anchor_file,allow_pickle=False) as f:
                reference = dict(f)
            assert reference['ids'].tolist() == roster
            chosen = {r['record_id']:int(r['selected_slice_index']) for r in requests if r['role']==role}
            assert set(chosen) <= set(roster)
            for a in range(0,len(roster),loader.batch_size):
                ids = roster[a:a+loader.batch_size]
                pick = [i for i,r in enumerate(ids) if r in chosen]
                if not pick:
                    continue
                records, modalities, y = default_collate([loader.dataset[a+j] for j in range(len(ids))])
                assert list(records) == ids and y.tolist() == reference['labels'][a:a+len(ids)].tolist()
                octs = modalities[1].float().contiguous().cuda()
                assert octs.shape[1:] == (1,3,448,448)
                anchor = oct_first({1:octs}).float().cpu().numpy()
                expected = reference['OCT_first'][a:a+len(ids)]
                assert np.array_equal(anchor,expected), (role,a,float(np.abs(anchor-expected).max()))
                changed = octs.clone()
                for j in pick:
                    paths = sorted(ids[j].split(',')[1].split())
                    slot = chosen[ids[j]]
                    assert 0 <= slot < len(paths)
                    if slot:
                        raw = read_rgb_image(Path(loader.dataset.img_root)/paths[slot])
                        new = loader.dataset.aug_img(raw,1)
                        changed[j,0] = torch.as_tensor(new,device=octs.device,dtype=octs.dtype)
                support = oct_first({1:changed}).float().cpu().numpy()
                assert all(np.array_equal(anchor[j],support[j]) for j in pick if chosen[ids[j]]==0)
                for j in pick:
                    produced.append((role,ids[j],chosen[ids[j]],int(y[j]),anchor[j],support[j]))
            print(json.dumps(dict(role=role,records=len(chosen),seconds=time.monotonic()-started)),flush=True)
    assert len(produced) == 15 and state_hash(model) == state
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(sha(q) == h for q,h in inputs.items())
    src = HERE/'candidate_first_stage.npz'
    role,ids,slice_index,labels,anchor,support = zip(*produced)
    with src.open('xb') as f:
        np.savez_compressed(f,role=np.asarray(role),ids=np.asarray(ids),selected_slice_index=np.asarray(slice_index),
                            labels=np.asarray(labels),anchor=np.stack(anchor),same_slice=np.stack(support))
    save('completed.json',dict(records=15, first_slice_exact=True, state_SHA256=state, output_SHA256=sha(src),
                               source_SHA256={str(q):h for q,h in inputs.items()}, formal_test=False, training_updates=0,
                               seconds=time.monotonic()-started))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        save('failure.json',dict(traceback=traceback.format_exc()))
        raise
