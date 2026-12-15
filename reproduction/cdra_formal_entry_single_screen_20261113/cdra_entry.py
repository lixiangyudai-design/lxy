"""Standalone deployable EI+MSRA+mean+median+CDRA wrapper. Historical code is untouched."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch import nn
from cdra_probe_module import TemporaryCDRA
from median_readout import CenteredMedianEvidence


def exact(a,b,name):
    if not torch.equal(a,b):
        raise AssertionError(f'{name}: max_abs={float((a.float()-b.float()).abs().max())}')


def packed(cfp,bags):
    octs=cfp.new_zeros((len(bags),max(map(len,bags)),768))
    mask=torch.zeros(octs.shape[:2],device=cfp.device,dtype=torch.bool)
    for i,bag in enumerate(bags):
        octs[i,:len(bag)]=bag
        mask[i,:len(bag)]=True
    return cfp,octs,mask


class CDRAEntry(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base.eval().requires_grad_(False)
        self.cdra=TemporaryCDRA().to(next(base.parameters()).device).float()
        self.median=CenteredMedianEvidence().to(next(base.parameters()).device).eval()
        assert sum(p.numel() for p in self.cdra.parameters())==149024

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        self.median.eval()
        self.cdra.train(mode)
        return self

    @staticmethod
    def valid_mean(oct_images,valid):
        return torch.stack([row[m].mean(0) for row,m in zip(oct_images,valid)])

    def adapt(self,cfp,oct_images,valid):
        with torch.autocast(cfp.device.type,enabled=False):
            return self.cdra(cfp.float(),oct_images.float(),valid)

    def direct_readout(self,cfp,oct_images,valid):
        pooled=self.valid_mean(oct_images,valid)
        with torch.autocast(cfp.device.type,dtype=torch.bfloat16):
            sf=self.base.second_backbones['0'].fc(cfp)
            so=self.base.second_backbones['1'].fc(pooled)
            per_slot=[]
            for slot in range(oct_images.shape[1]):
                source=torch.where(valid[:,slot,None],oct_images[:,slot],oct_images[:,0])
                per_slot.append(self.base.second_backbones['1'].fc(source).float())
            dense=torch.stack(per_slot,1)
            bags=[row[m] for row,m in zip(dense,valid)]
            route=torch.softmax(self.base.route(torch.cat([cfp,pooled],1).detach()),1)
        corrected=self.median(so,bags)
        branch=torch.stack([sf.float(),corrected],1)
        prediction=(branch.detach()*route.unsqueeze(-1)).sum(1)
        fusion_for_loss=(branch*route.detach().unsqueeze(-1)).sum(1)
        exact(prediction,fusion_for_loss,'training/inference forward equality')
        return dict(CFP=sf.float(),OCT=so.float(),corrected=corrected,route=route,
                    per_image_scores=bags,prediction=prediction,fusion_for_loss=fusion_for_loss,
                    pooled=pooled,new_f=cfp,new_o=oct_images)

    def forward_cached(self,cfp,oct_images,valid):
        f,o=self.adapt(cfp,oct_images,valid)
        return self.direct_readout(f,o,valid)

    @contextmanager
    def original_hooks(self):
        ctx=dict(anchor=None,f=None,o=None,scorebags=None,cls={},prompts={},native_O=None)
        handles=[]
        def anchor(module,args):
            if ctx['anchor'] is not None:return ({1:ctx['anchor']},)
        handles.append(self.base.first_backbones['1'].register_forward_pre_hook(anchor))
        for key in ['0','1']:
            def norm(module,args,out,key=key):
                feature=ctx['f'] if key=='0' else ctx['o']
                value=out
                if feature is not None:
                    value=torch.cat([feature.to(out.dtype)[:,None,:],out[:,1:]],1)
                ctx['cls'][key]=value[:,0].detach().clone()
                return value
            handles.append(self.base.second_backbones[key].backbone.norm.register_forward_hook(norm))
        for key in self.base.projs_cls:
            def prompt(module,args,out,key=key):ctx['prompts'][key]=out.detach().clone()
            handles.append(self.base.projs_cls[key].register_forward_hook(prompt))
        def correction(module,args,out):
            ctx['native_O']=out
            if ctx['scorebags'] is not None:return self.median(out,ctx['scorebags'])
        handles.append(self.base.second_backbones['1'].fc.register_forward_hook(correction))
        try:yield ctx
        finally:
            for handle in handles:handle.remove()

    def images_for_slots(self,xs,paths,dataset):
        from data.dataset import read_rgb_image
        views=[xs[1]]
        for slot in range(1,max(map(len,paths))):
            images=[dataset.aug_img(read_rgb_image(Path(dataset.img_root)/(ps[slot] if slot<len(ps) else ps[0])),1)[None] for ps in paths]
            x=torch.from_numpy(np.stack(images)).float().contiguous().to(xs[1].device)
            assert x.stride()==xs[1].stride(),'Input layout changed'
            views.append(x)
        return views

    def capture(self,xs,paths,dataset):
        views=self.images_for_slots(xs,paths,dataset)
        groups=[[] for _ in paths]
        with self.original_hooks() as ctx,torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            r0=self.base(xs)
            cfp=ctx['cls']['0'].clone()
            prompts={k:v.clone() for k,v in ctx['prompts'].items()}
            for j in range(len(paths)):groups[j].append(ctx['cls']['1'][j].clone())
            for slot,v in enumerate(views[1:],1):
                ctx['anchor']=xs[1]
                rr=self.base({0:xs[0],1:v})
                exact(ctx['cls']['0'],cfp,'fixed CFP before CDRA')
                for k,p in prompts.items():exact(ctx['prompts'][k],p,'fixed INT before CDRA')
                for k in r0[1]:exact(rr[1][k],r0[1][k],'fixed stage1 before CDRA')
                for j,ps in enumerate(paths):
                    if slot<len(ps):groups[j].append(ctx['cls']['1'][j].clone())
        f=cfp.detach().clone()
        bags=[torch.stack(g).detach().clone().float() for g in groups]
        return packed(f.float(),bags),views,prompts

    def readout_through_original_forward(self,xs,views,paths,new_f,new_o,valid):
        """Run actual EIFusion.forward with only postnorm CLS injection and old median hook."""
        scores=[]
        with self.original_hooks() as ctx:
            ctx['anchor']=xs[1]
            ctx['f']=new_f
            for slot,view in enumerate(views):
                ctx['o']=torch.where(valid[:,slot,None],new_o[:,slot],new_o[:,0])
                ctx['scorebags']=None
                with torch.autocast('cuda',dtype=torch.bfloat16):rr=self.base({0:xs[0],1:view})
                scores.append(rr[2][1].float())
            dense=torch.stack(scores,1)
            bags=[row[m] for row,m in zip(dense,valid)]
            ctx['anchor']=None
            ctx['o']=self.valid_mean(new_o,valid)
            ctx['scorebags']=bags
            with torch.autocast('cuda',dtype=torch.bfloat16):result=self.base(xs)
            native_o=ctx['native_O'].float()
            second=result[2];route=result[3]
            loss_logits=(torch.stack([second[0].float(),second[1].float()],1)*route.detach().unsqueeze(-1)).sum(1)
            exact(result[0],loss_logits,'actual original-forward training/inference equality')
            return dict(CFP=second[0].float(),OCT=native_o,corrected=second[1].float(),route=route,
                        per_image_scores=bags,prediction=result[0],fusion_for_loss=loss_logits,
                        new_f=new_f,new_o=new_o,pooled=ctx['o'])

    def forward(self,xs,paths,dataset):
        features,views,prompts=self.capture(xs,paths,dataset)
        f,o=self.adapt(*features)
        return self.readout_through_original_forward(xs,views,paths,f,o,features[2])
