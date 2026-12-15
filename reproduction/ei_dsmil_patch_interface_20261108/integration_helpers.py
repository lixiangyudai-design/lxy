"""Prepared, unexecuted on real EI: temporary readout hooks and gradient checks.

The original EI source is not edited. The pool is not registered in the frozen
EI model, so original state hashing remains directly comparable.
"""
from contextlib import contextmanager
import torch
from torch.nn import functional as F


def apply_pool(pool, bags):
    # Match the existing per-record, postnorm CLS mean precision (FP32).
    # This explicitly does not claim native BF16 NKM inverse support.
    device=bags[0].device
    with torch.autocast(device.type, enabled=False):
        return torch.stack([pool(bag.float()[None])[0] for bag in bags])


@contextmanager
def controlled_readout(model):
    ctx={'anchor':None,'override':None,'cls':{},'prompts':{},'route_input':None}
    handles=[]
    def anchor(module,args):
        if ctx['anchor'] is not None:return ({1:ctx['anchor']},)
    handles.append(model.first_backbones['1'].register_forward_pre_hook(anchor))
    for key in ['0','1']:
        def norm(module,args,out,key=key):
            value=out
            if key=='1' and ctx['override'] is not None:
                value=out.clone();value[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][key]=value[:,0].detach().clone()
            return value
        handles.append(model.second_backbones[key].backbone.norm.register_forward_hook(norm))
    for key in model.projs_cls:
        def prompt(module,args,out,key=key):ctx['prompts'][key]=out.detach().clone()
        handles.append(model.projs_cls[key].register_forward_hook(prompt))
    def route(module,args):ctx['route_input']=args[0].detach().clone()
    handles.append(model.route.register_forward_pre_hook(route))
    try:yield ctx
    finally:
        for handle in handles:handle.remove()


def frozen_forward(model,x,ctx,pooled=None,anchor=None):
    ctx.update(override=pooled,anchor=anchor,cls={},prompts={},route_input=None)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        result=model(x)
    return result,{k:v.clone() for k,v in ctx['cls'].items()},{k:v.clone() for k,v in ctx['prompts'].items()}


def collect_bags(model,loader,ids,x,ctx):
    """Same anchored stage1 / candidate ordering / contiguous layout as baseline."""
    from pathlib import Path
    import numpy as np
    from data.dataset import read_rgb_image
    base,c0,prompts=frozen_forward(model,x,ctx)
    paths=[sorted(rid.split(',')[1].split()) for rid in ids]
    assert all(paths)
    features=[[c0['1'][i].clone()] for i in range(len(ids))]
    for slot in range(1,max(map(len,paths))):
        views=[]
        for paths_i in paths:
            selected=paths_i[slot] if slot<len(paths_i) else paths_i[0]
            views.append(loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/selected),1)[None])
        view=torch.from_numpy(np.stack(views)).float().contiguous().to(x[1].device)
        assert view.stride()==x[1].stride()
        extra,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
        assert torch.equal(extra[2][0],base[2][0]) and torch.equal(cls['0'],c0['0'])
        assert all(torch.equal(pr[k],v) for k,v in prompts.items())
        assert all(torch.equal(extra[1][m],base[1][m]) for m in [0,1])
        for i,p in enumerate(paths):
            if slot<len(p):features[i].append(cls['1'][i].clone())
    # Clone outside inference mode, giving ordinary tensors for later autograd.
    bags=[torch.stack(items).detach().clone() for items in features]
    mean=torch.stack([bag.mean(0) for bag in bags])
    result,cls,pr=frozen_forward(model,x,ctx,pooled=mean)
    assert torch.equal(cls['1'],mean) and torch.equal(cls['0'],c0['0'])
    assert torch.equal(result[2][0],base[2][0])
    assert all(torch.equal(pr[k],v) for k,v in prompts.items())
    return base,result,bags,c0,prompts


def gradient_probe(model,pool,x,bags,y,ctx,tp):
    """Differentiate existing losses only; never call Processor.fit/optimizer."""
    assert all(not p.requires_grad for p in model.parameters())
    assert all(not m.training for m in model.modules())
    pooled=apply_pool(pool,bags)
    ctx.update(override=pooled,anchor=None,cls={},prompts={},route_input=None)
    with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        scores,first,second,route=model(x)
        perf=torch.stack([F.cross_entropy(second[m],y,reduction='none') for m in [0,1]])
        target=(perf*torch.tensor(tp['prior_gaps'],device=y.device)[:,None]).argmin(0).detach()
        assert tp.get('route_loss_impl','nll')=='nll' and tp['score_sup'] is True
        losses={'fusion_CE':F.cross_entropy(scores,y),'route_NLL':F.nll_loss(torch.log(route+1e-8),target)}
        for stage,values in [('first',first),('second',second)]:
            for m in [0,1]:losses[f'{stage}_{m}_CE']=F.cross_entropy(values[m],y)
        total=losses['fusion_CE']*tp['mm_loss_weight']+losses['route_NLL']*tp['route_sup_loss_weight']
        total+=sum(losses[f'first_{m}_CE'] for m in [0,1])*tp['first_single_loss_weight']
        total+=sum(losses[f'second_{m}_CE'] for m in [0,1])*tp['second_single_loss_weight']
        losses['configured_total']=total
    rows=[];named=list(pool.named_parameters())
    for key,loss in losses.items():
        grads=torch.autograd.grad(loss,[v for n,v in named],allow_unused=True,retain_graph=True) if loss.requires_grad else [None]*len(named)
        for (name,param),grad in zip(named,grads):
            if grad is not None:assert torch.isfinite(grad).all()
            rows.append(dict(loss=key,parameter=name,present=grad is not None,norm=None if grad is None else float(grad.norm()),loss_value=float(loss.detach())))
    assert any(r['norm'] and r['norm']>0 for r in rows if r['loss']=='second_1_CE' and r['parameter'].endswith('layers.2.weight'))
    assert all(not r['present'] for r in rows if r['loss'] in ['fusion_CE','route_NLL','first_0_CE','first_1_CE','second_0_CE'])
    assert all(p.grad is None for p in model.parameters()) and all(p.grad is None for p in pool.parameters())
    ctx['override']=None
    return rows
