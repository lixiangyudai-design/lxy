"""Isolated differentiable version of the audited anchored-stage1 CLS mean.

No changes to upstream files. Additional views are augmented under a restored
RNG stream. Both arms keep exactly the original random stage1 anchor.
"""
from pathlib import Path
import hashlib,random
import numpy as np
import torch
from data.dataset import mmc_amdDataset,read_rgb_image
from reproduction.msra_scale_condition_control_20261031.mean_validation import preserve_rng


class TaggedID(str):
    def __new__(cls,value,selected=None):
        obj=super().__new__(cls,value);obj.selected=selected;return obj


class TaggedDataset(mmc_amdDataset):
    def get_img_paths(self,raw_path):
        value=super().get_img_paths(raw_path)
        self._selected={int(k):str(Path(v[0]).relative_to(self.img_root)) for k,v in value.items()}
        return value
    def __getitem__(self,index):
        rid,images,y=super().__getitem__(index)
        return TaggedID(rid,dict(self._selected)),images,y


def prepare_views(ids,selected,xs,dataset,step):
    """All images of each record exactly once, augmented anchor reused exactly."""
    paths=[sorted(str(rid).split(',')[1].split()) for rid in ids]
    assert all(len(p)==len(set(p)) for p in paths)
    anchors=[s[1] for s in selected]
    assert all(a in p for a,p in zip(anchors,paths))
    rest=[[x for x in p if x!=a] for p,a in zip(paths,anchors)]
    views=[];metadata=[]
    with preserve_rng():
        for slot in range(max(map(len,rest))):
            batch=[];row=[]
            for i,(rid,p) in enumerate(zip(ids,rest)):
                if slot>=len(p):
                    batch.append(xs[1][i].detach().cpu().numpy());row.append(None);continue
                image=p[slot]
                seed=int.from_bytes(hashlib.sha256(f'fixed0|{step}|{i}|{rid}|{image}'.encode()).digest()[:4],'little')
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                array=dataset.aug_img(read_rgb_image(Path(dataset.img_root)/image),1)[None].astype('float32')
                batch.append(array);row.append(dict(path=image,seed=seed,sha256=hashlib.sha256(array.tobytes()).hexdigest()))
            value=torch.from_numpy(np.stack(batch)).float().contiguous().to(xs[1].device)
            assert value.shape==xs[1].shape and value.stride()==xs[1].stride()
            views.append(value);metadata.append(row)
    return dict(paths=paths,anchors=anchors,rest=rest,views=views,augmentation=metadata)


def bag_forward(model,original,xs,bag,retain=False):
    """Native EI forwards; attached CLS mean at OCT norm; no changed detach."""
    ctx={'anchor':None,'override':None,'cls':{}};handles=[];saved=[]
    def first_anchor(module,args):
        if ctx['anchor'] is not None:return ({1:ctx['anchor']},)
    handles.append(model.first_backbones['1'].register_forward_pre_hook(first_anchor))
    for key in ['0','1']:
        def norm(module,args,out,key=key):
            if key=='1' and ctx['override'] is not None:
                out=out.clone();out[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][key]=out[:,0]
            return out
        handles.append(model.second_backbones[key].backbone.norm.register_forward_hook(norm))
    try:
        result=original(xs)
        c0=dict(ctx['cls']);first_scores=result[1]
        features=[{path:c0['1'][i]} for i,path in enumerate(bag['anchors'])]
        if retain and c0['1'].requires_grad:c0['1'].retain_grad();saved.append(c0['1'])
        if not bag['views']:return result,dict(view_cls=saved,counts=list(map(len,bag['paths'])))
        for slot,view in enumerate(bag['views']):
            ctx['anchor']=xs[1]
            other=original({0:xs[0],1:view});cls=dict(ctx['cls'])
            assert all(torch.equal(other[1][m],first_scores[m]) for m in [0,1])
            assert torch.equal(cls['0'],c0['0']) and torch.equal(other[2][0],result[2][0])
            if retain and cls['1'].requires_grad:cls['1'].retain_grad();saved.append(cls['1'])
            for i,p in enumerate(bag['rest']):
                if slot<len(p):features[i][p[slot]]=cls['1'][i]
        # Sorted native-dtype accumulation exactly matches the authority evaluator.
        pooled=torch.stack([torch.stack([f[path] for path in paths]).mean(0) for f,paths in zip(features,bag['paths'])])
        ctx['anchor']=None;ctx['override']=pooled
        final=original(xs)
        assert torch.equal(ctx['cls']['1'],pooled) and torch.equal(ctx['cls']['0'],c0['0'])
        assert torch.equal(final[2][0],result[2][0])
        for i,paths in enumerate(bag['paths']):
            if len(paths)==1:assert torch.equal(final[0][i],result[0][i])
        return final,dict(view_cls=saved,counts=list(map(len,bag['paths'])))
    finally:
        for h in handles:h.remove()
