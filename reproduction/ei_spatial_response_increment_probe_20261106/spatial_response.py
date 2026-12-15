"""Frozen local-neighbour response descriptors; no clinical interpretation.

Keeps the previous CLS-classifier directions solely as a descriptive projection.
No original EI module is modified; no learned parameters here.
"""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def projected_maps(tokens,weight,bias,*,grid,register_tokens,prompt_tokens):
    height,width=map(int,grid);prefix=1+int(register_tokens);patches=height*width
    assert tokens.ndim==3 and tokens.shape[1:]==(prefix+patches+int(prompt_tokens),768)
    assert weight.shape==(4,768) and bias.shape==(4,)
    with torch.autocast(tokens.device.type,enabled=False):
        score=F.linear(tokens[:,prefix:prefix+patches].float(),weight.float(),bias.float())
        score=score-score.mean(-1,keepdim=True)
        maps=score.reshape(len(tokens),height,width,4).permute(0,3,1,2).contiguous()
    assert torch.isfinite(maps).all() and not maps.requires_grad
    return maps


def permute_maps(maps,keys,*,split,modality,seed=20261106):
    """Same patch-vector histogram, but labels-independent within-image shuffle.

    Keys are integer source ordinals, not labels, diagnoses or patient IDs.
    All4 channels use the same spatial permutation in each map.
    """
    a=np.asarray(maps,dtype=np.float64);assert a.ndim==4 and a.shape[1]==4 and len(a)==len(keys)
    out=np.empty_like(a)
    for i,k in enumerate(keys):
        assert isinstance(int(k),int)
        tag=f'{seed}|{split}|{modality}|{int(k)}'.encode()
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8],'little'))
        flat=a[i].reshape(4,-1);perm=rng.permutation(flat.shape[1]);out[i]=flat[:,perm].reshape(a.shape[1:])
    return out


def neighbour_descriptor(maps):
    """[images,4,H,W] -> [images,32]: H/V4x4 neighbour cross-products.

    Spatial mean removal and one RMS per image remove global level/energy.
    Numeric floor1e-12 only protects constant maps; no fitted threshold.
    These are adjacency statistics, not inferred lesions or anatomical axes.
    """
    a=np.asarray(maps,dtype=np.float64);assert a.ndim==4 and a.shape[1]==4 and min(a.shape[2:])>1
    assert np.isfinite(a).all()
    centered=a-a.mean(axis=(2,3),keepdims=True)
    scale=np.sqrt((centered*centered).mean(axis=(1,2,3),keepdims=True))
    u=centered/np.maximum(scale,1e-12)
    def cross(x,y):
        left=x.reshape(len(x),4,-1);right=y.reshape(len(y),4,-1)
        return (left@right.transpose(0,2,1)/left.shape[-1]).reshape(len(x),16)
    horizontal=cross(u[:,:,:,:-1],u[:,:,:,1:]);vertical=cross(u[:,:,:-1,:],u[:,:,1:,:])
    out=np.concatenate([horizontal,vertical],axis=1).astype(np.float32)
    assert out.shape==(len(a),32) and np.isfinite(out).all()
    return out


def record_descriptors(cfp_maps,oct_maps,offsets,*,split,shuffled):
    """One native CFP map + equal mean across valid OCT-map descriptors ->64."""
    cf=np.asarray(cfp_maps);oc=np.asarray(oct_maps);offsets=np.asarray(offsets)
    assert offsets.shape==(len(cf)+1,) and offsets[0]==0 and offsets[-1]==len(oc) and (np.diff(offsets)>0).all()
    if shuffled:
        cf=permute_maps(cf,range(len(cf)),split=split,modality='CFP')
        oc=permute_maps(oc,range(len(oc)),split=split,modality='OCT')
    fd=neighbour_descriptor(cf);od=neighbour_descriptor(oc)
    bag=np.stack([od[int(lo):int(hi)].astype(np.float64).mean(0).astype(np.float32) for lo,hi in zip(offsets[:-1],offsets[1:])])
    return np.concatenate([fd,bag],1)


def unit():
    stripe=np.ones((32,32),dtype=np.float64);stripe[:,16:]=-1
    checker=np.where(np.indices((32,32)).sum(0)%2==0,1.,-1.)
    a=np.stack([stripe,-stripe,np.zeros_like(stripe),np.zeros_like(stripe)])[None]
    b=np.stack([checker,-checker,np.zeros_like(checker),np.zeros_like(checker)])[None]
    def old_moments(x):
        v=x.transpose(0,2,3,1).reshape(1,-1,4);mu=v.mean(1);d=v-mu[:,None,:]
        return mu,d.transpose(0,2,1)@d/v.shape[1]
    ma,ca=old_moments(a);mb,cb=old_moments(b)
    assert np.array_equal(ma,mb) and np.array_equal(ca,cb)
    assert not np.array_equal(neighbour_descriptor(a),neighbour_descriptor(b))
    shuffled=permute_maps(a,[0],split='SYNTHETIC',modality='OCT')
    assert np.array_equal(shuffled,permute_maps(a,[0],split='SYNTHETIC',modality='OCT'))
    assert np.array_equal(np.sort(a.reshape(1,4,-1),axis=2),np.sort(shuffled.reshape(1,4,-1),axis=2))
    offsets=np.array([0,1]);r=record_descriptors(a,a,offsets,split='SYNTHETIC',shuffled=False)
    assert r.shape==(1,64) and np.array_equal(r[:,:32],r[:,32:])
    assert np.array_equal(neighbour_descriptor(np.zeros_like(a)),np.zeros((1,32),np.float32))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0);head=torch.nn.Linear(1628,4);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
        x=torch.randn(8,1628);base=torch.randn(8,4);out=base+head(x)
        assert torch.equal(out,base) and sum(v.numel() for v in head.parameters())==6516
        F.cross_entropy(out,torch.arange(8)%4).backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.norm()>0 for v in head.parameters())
        head.zero_grad(set_to_none=True)
    return dict(status='SYNTHETIC_PASS_ONLY',equal_patch_histograms=True,equal_previous_mean_covariance=True,
        different_neighbour_descriptors=True,shuffle_reproducible=True,shuffle_preserves_patch_vectors=True,
        single_OCT_supported=True,zero_map_finite=True,record_descriptor_dimensions=64,
        diagnostic_readout_parameters=6516,zero_initialization_exact=True,synthetic_gradient_finite_nonzero=True,
        optimizer_instances=0,parameter_updates=0,original_EI_instantiated=False,real_feature_extraction='NOT_RUN',disease_discrimination='NOT_TESTED')

if __name__=='__main__':
    import json
    print(json.dumps(unit(),indent=2))
