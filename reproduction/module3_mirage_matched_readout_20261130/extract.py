"""Frozen, official MIRAGE feature extraction on the three approved record rosters."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
CHAIN = HERE.parent/'ei_correction_calibration_protocol_20261118'
sys.path.insert(0,str(HERE/'deps'))
from safetensors.torch import load_file
from mirage_hf import MIRAGEWrapper


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def snapshot(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(image_root):
    began = time.monotonic()
    plan = json.loads((HERE/'protocol.json').read_text())
    weights, code, split_file = HERE/'model.safetensors',HERE/'mirage_hf.py',CHAIN/'split_execution.json'
    for path,key in [(weights,'weights'),(code,'code'),(split_file,'split')]:
        assert sha(path)==plan[key+'_SHA256'], path
    split = json.loads(split_file.read_text(encoding='utf-8-sig'))
    roles = plan['roles']
    ids = [r for key in roles for r in split[key]]
    assert len(set(ids))==len(ids)==609
    counts = np.array([len(r.split(',')[1].split()) for r in ids])
    offsets = np.r_[0,np.cumsum(counts)]
    paths = [n for r in ids for n in sorted(r.split(',')[1].split())]
    assert len(set(paths))==len(paths)==950
    root = image_root.resolve(strict=True)
    files = [(root/name).resolve(strict=True) for name in paths]
    assert all(f.is_relative_to(root) and f.is_file() for f in files)
    input_hashes = {name:sha(path) for name,path in zip(paths,files)}
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    dev = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    net = MIRAGEWrapper().eval().requires_grad_(False)
    state = load_file(str(weights))
    assert all(key.startswith('model.') for key in state)
    net.load_state_dict({key.removeprefix('model.'): value for key, value in state.items()}, strict=True)
    del state
    before = snapshot(net)
    net = net.to(dev)
    out = []
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for start in range(0,len(files),8):
            photo = []
            for path in files[start:start+8]:
                with Image.open(path) as image:
                    gray = image.resize((512,512),Image.Resampling.BILINEAR).convert('L')
                    photo.append(np.array(gray,dtype=np.float32))
            x = torch.from_numpy(np.stack(photo)[:,None]).to(dev)/255.0
            features = net({'bscan':x})
            assert features.shape==(len(x),257,768) and torch.isfinite(features).all()
            out.append(features[:,-1].cpu().numpy())
            if (start+8)%128==0 or start+8>=len(files):
                print(f'{min(start+8,len(files))}/{len(files)} slices',flush=True)
    all_slices = np.concatenate(out)
    means = np.stack([all_slices[i:j].mean(0) for i,j in zip(offsets[:-1],offsets[1:])])
    assert means.shape==(609,768) and snapshot(net)==before
    assert all(p.grad is None and not p.requires_grad for p in net.parameters())
    assert all(not layer.training for layer in net.modules())
    path = HERE/'mirage_embeddings.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,ids=np.asarray(ids),counts=counts,offsets=offsets,paths=np.asarray(paths),
                            mean=means,slices=all_slices)
    manifest = dict(records=609,slices=950,roles=roles,trained_parameters=0,official_test_read=False,
                    input_SHA256=input_hashes,output_SHA256=sha(path),frozen_state_before_and_after_SHA256=before,
                    device=torch.cuda.get_device_name(),torch_version=torch.__version__,
                    max_torch_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-began)
    with (HERE/'extraction_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(manifest,f,indent=2)
    print('Completed frozen extraction.',manifest['seconds'],flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
