"""Independent CPU-only delta and file verification. No model inference."""
import hashlib,json,os
from pathlib import Path
import torch
torch.set_num_threads(4)
ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
OUT=ROOT/'reproduction/fusion_gradient_repair_20261021'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def canonical(items):
    h=hashlib.sha256()
    for n,t in sorted(items):
        t=t.detach().cpu().contiguous()
        h.update(n.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
ref=read(OUT/'baseline_msra_reference.json')
assert sha(ref['checkpoint'])==ref['checkpoint_sha256']
base=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
results={}
for arm in ['control','repair']:
    c=read(OUT/arm/'completed.json');assert c['state']=='completed' and c['iterations']==441
    for kind,pathkey,hashkey in [('best','checkpoint','checkpoint_sha256'),('final','final_delta','final_delta_sha256')]:
        path=Path(c[pathkey]);assert sha(path)==c[hashkey]
        d=torch.load(path,map_location='cpu',weights_only=True)
        assert d['format']=='EI_MSRA_fusion_gradient_delta_v1' and d['arm']==arm
        assert d['base_checkpoint_sha256']==ref['checkpoint_sha256']
        ms=d['MSRA_state_dict']
        expected={n.removeprefix('smsa_adapters.'):v for n,v in base.items() if n.startswith('smsa_adapters.')}
        assert ms.keys()==expected.keys() and len(ms)==28 and sum(v.numel() for v in ms.values())==198016
        for n,v in ms.items():assert v.shape==expected[n].shape and torch.isfinite(v).all()
        reconstructed=dict(base)
        reconstructed.update({'smsa_adapters.'+n:v for n,v in ms.items()})
        # All original EI tensors remain precisely those loaded from the base.
        frozen=[n for n in base if not n.startswith('smsa_adapters.')]
        assert all(torch.equal(base[n],reconstructed[n]) for n in frozen)
        h=canonical(reconstructed.items());assert h==d['full_model_state_sha256']
        movement={}
        for modal in ['0','1']:
            n=modal+'.up.weight';a=ms[n].float();b=expected[n].float()
            movement[modal]={'up_delta_norm':float((a-b).norm()),'initial_up_norm':float(b.norm()),'relative_up_delta_norm':float((a-b).norm()/(b.norm()+1e-30)),'up_nonzero':bool((a!=0).any())}
        results[arm+'_'+kind]={'sha256':sha(path),'full_state_sha256':h,'frozen_original_tensors':len(frozen),'MSRA_tensors':len(ms),'iteration':d['iteration'],'MSRA_movement':movement,'passed':True}
    i=read(OUT/arm/'initialization.json')
    assert all(sha(p)==h for p,h in i['source_input_sha256'].items())
manifest=read(OUT/'image_manifest.json');assert all(sha(p)==h for p,h in manifest.items())
receipt={'state':'passed','CPU_only':True,'no_inference':True,'deltas':results,'all_source_input_files_match':True,'image_files_checked':len(manifest),'files':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.npz','.pt']}}
with (OUT/'independent_CPU_verification.json').open('x') as f:json.dump(receipt,f,indent=2)
os.sync();print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
