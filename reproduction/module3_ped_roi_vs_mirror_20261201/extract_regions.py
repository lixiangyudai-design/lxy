"""One shared MIRAGE pass for both location-matched feature pools."""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'module3_mirage_matched_readout_20261130'
sys.path.insert(0,str(BASE))
from extract import Image,MIRAGEWrapper,load_file,sha,snapshot,torch


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def overlap(box,shape):
    if box is None:
        return np.ones((16,16),dtype=np.float64)/256
    h,w=shape
    x0,y0,x1,y1=box
    cols=np.linspace(0,w,17)
    rows=np.linspace(0,h,17)
    dx=np.maximum(0,np.minimum(x1,cols[1:])-np.maximum(x0,cols[:-1]))
    dy=np.maximum(0,np.minimum(y1,rows[1:])-np.maximum(y0,rows[:-1]))
    weights=dy[:,None]*dx[None,:]
    assert np.isclose(weights.sum(),(x1-x0)*(y1-y0)) and weights.sum()>0
    return weights/weights.sum()


def main(root):
    started=time.monotonic()
    original=read(BASE/'extraction_receipt.json')
    source=read(BASE/'protocol.json')
    geometry=read(HERE/'boxes_receipt.json')
    assert geometry['boxes_SHA256']==sha(HERE/'boxes.jsonl') and geometry['no_test']
    assert sha(BASE/'mirage_embeddings.npz')==original['output_SHA256']
    with np.load(BASE/'mirage_embeddings.npz',allow_pickle=False) as file:
        ids,counts,off,paths,global_old=(file[key] for key in ('ids','counts','offsets','paths','slices'))
    records=[json.loads(line) for line in (HERE/'boxes.jsonl').read_text().splitlines()]
    assert [r['path'] for r in records]==paths.tolist() and len(paths)==950
    assert geometry['segments']==len(paths) and geometry['replayed_masks']==24
    weights=[]
    for r in records:
        a,b=(overlap(r[key],r['shape']) for key in ('candidate','mirror'))
        np.testing.assert_allclose(a[:,::-1],b,atol=1e-12,rtol=0)
        weights.append(np.stack((a.ravel(),b.ravel())).astype(np.float32))
    assert np.allclose(np.stack(weights).sum(-1),1)
    model=MIRAGEWrapper().eval().requires_grad_(False)
    weight_file=BASE/'model.safetensors'
    assert sha(weight_file)==source['weights_SHA256'] and sha(BASE/'mirage_hf.py')==source['code_SHA256']
    state=load_file(str(weight_file))
    assert all(key.startswith('model.') for key in state)
    model.load_state_dict({k.removeprefix('model.'):v for k,v in state.items()},strict=True)
    del state
    before=snapshot(model)
    assert before==original['frozen_state_before_and_after_SHA256']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    model.to('cuda')
    torch.cuda.reset_peak_memory_stats()
    root=root.resolve(strict=True)
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(paths),8):
            pictures=[]
            for name in paths[i:i+8]:
                path=(root/name).resolve(strict=True)
                assert path.is_relative_to(root) and sha(path)==original['input_SHA256'][name]
                with Image.open(path) as f:
                    img=f.resize((512,512),Image.Resampling.BILINEAR).convert('L')
                    pictures.append(np.array(img,dtype=np.float32))
            x=torch.from_numpy(np.stack(pictures)[:,None]).to('cuda')/255.
            z=model({'bscan':x})
            assert z.shape==(len(x),257,768) and z.dtype==torch.float32 and torch.isfinite(z).all()
            np.testing.assert_array_equal(z[:,-1].cpu().numpy(),global_old[i:i+len(x)])
            w=torch.from_numpy(np.stack(weights[i:i+len(x)])).to('cuda')
            pooled=torch.einsum('brp,bpd->brd',w,z[:,:-1]).cpu().numpy()
            outputs.append(pooled)
            if (i+8)%128==0 or i+8>=len(paths):
                print(f'MIRAGE regions {min(i+8,len(paths))}/{len(paths)} slices',flush=True)
    after=snapshot(model)
    assert after==before and all(p.grad is None and not p.requires_grad for p in model.parameters())
    per_slice=np.concatenate(outputs)
    has_box=np.array([r['candidate'] is not None for r in records])
    identical=np.array([r['candidate']==r['mirror'] for r in records])
    np.testing.assert_array_equal(per_slice[identical,0],per_slice[identical,1])
    average=np.stack([per_slice[a:b].mean(0) for a,b in zip(off[:-1],off[1:])])
    valid=np.array([has_box[a:b].any() for a,b in zip(off[:-1],off[1:])])
    assert average.shape==(609,2,768) and np.isfinite(average).all()
    data=HERE/'region_features.npz'
    with data.open('xb') as f:
        np.savez_compressed(f,ids=ids,counts=counts,paths=paths,offsets=off,available=valid,
                            slice_has_box=has_box,mean=average,slices=per_slice)
    receipt=dict(features_SHA256=sha(data),protocol_SHA256=sha(HERE/'protocol.json'),
                 mirrored_geometry_exact=True,global_cls_replay_exact=True,n_slices=len(paths),n_records=len(ids),
                 distinct_slice_boxes=int((~identical).sum()),n_records_with_boxes=int(valid.sum()),
                 weights_before=before,weights_after=after,finite=True,official_test_read=False,
                 seconds=time.monotonic()-started,peak_gpu_mem_MiB=torch.cuda.max_memory_allocated()/1024**2)
    with (HERE/'feature_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
