"""Existing anchored-stage1 / post-norm OCT CLS mean, only official val."""
from contextlib import contextmanager
from pathlib import Path
import random
import numpy as np
import torch
from data.dataset import read_rgb_image


@contextmanager
def preserve_rng():
    py=random.getstate();npstate=np.random.get_state();cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all()
    try:yield
    finally:
        random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(cpu)
        torch.cuda.set_rng_state_all(cuda)


def evaluate_mean(model,loader,device):
    assert len(loader.dataset)==79
    ctx=dict(anchor=None,override=None,cls={},prompts={});handles=[]
    def anchor(module,args):
        if ctx['anchor'] is not None:return ({1:ctx['anchor']},)
    handles.append(model.first_backbones['1'].register_forward_pre_hook(anchor))
    for key in ('0','1'):
        def norm_hook(module,args,out,key=key):
            value=out
            if key=='1' and ctx['override'] is not None:
                value=out.clone();value[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][key]=value[:,0].detach().clone();return value
        handles.append(model.second_backbones[key].backbone.norm.register_forward_hook(norm_hook))
    for key in model.projs_cls:
        def prompt_hook(module,args,out,key=key):ctx['prompts'][key]=out.detach().clone()
        handles.append(model.projs_cls[key].register_forward_hook(prompt_hook))
    def forward(xs):
        ctx['cls'].clear();ctx['prompts'].clear()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):result=model(xs)
        return result,{k:v.clone() for k,v in ctx['cls'].items()}
    ids_all=[];labels=[];singles=[];means=[];counts=[];gates=[]
    try:
        for ids,xs,y in loader:
            x={k:v.float().to(device) for k,v in xs.items()}
            ctx['anchor']=None;ctx['override']=None
            base,c0=forward(x);prompts={k:v.clone() for k,v in ctx['prompts'].items()}
            paths=[sorted(rid.split(',')[1].split()) for rid in ids]
            features=[[c0['1'][i].clone()] for i in range(len(ids))]
            def gate_rows(slot):
                for key,a in model.smsa_adapters.items():
                    if not hasattr(a,'_last_pi'):continue
                    for i,rid in enumerate(ids):
                        if key=='1' and slot>=len(paths[i]):continue
                        if key=='0' and slot>0:continue
                        gates.append(dict(record_id=rid,modality=key,OCT_slot=slot,
                                          weights=a._last_pi[i].tolist()))
            gate_rows(0)
            for slot in range(1,max(map(len,paths))):
                views=[]
                for p in paths:
                    selected=p[slot] if slot<len(p) else p[0]
                    views.append(loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/selected),1)[None])
                view=torch.from_numpy(np.stack(views)).float().contiguous().to(device)
                assert view.stride()==x[1].stride()
                ctx['anchor']=x[1];extra,cls=forward({0:x[0],1:view})
                assert all(torch.equal(extra[1][m],base[1][m]) for m in (0,1))
                assert all(torch.equal(ctx['prompts'][k],v) for k,v in prompts.items())
                assert torch.equal(extra[2][0],base[2][0]) and torch.equal(cls['0'],c0['0'])
                gate_rows(slot)
                for i,p in enumerate(paths):
                    if slot<len(p):features[i].append(cls['1'][i].clone())
            pooled=torch.stack([torch.stack(v).mean(0) for v in features])
            ctx['anchor']=None;ctx['override']=pooled
            final,cls=forward(x);ctx['override']=None
            assert torch.equal(cls['1'],pooled) and torch.equal(cls['0'],c0['0'])
            assert torch.equal(final[2][0],base[2][0])
            for i,p in enumerate(paths):
                if len(p)==1:assert torch.equal(final[0][i],base[0][i])
            ids_all+=list(ids);labels+=y.tolist();counts+=list(map(len,paths))
            singles.append(base[0].float().cpu().numpy());means.append(final[0].float().cpu().numpy())
    finally:
        for h in handles:h.remove()
    return dict(ids=np.array(ids_all),labels=np.array(labels),counts=np.array(counts),
                single=np.concatenate(singles),mean=np.concatenate(means)),gates
