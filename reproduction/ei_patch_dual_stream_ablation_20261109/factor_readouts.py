"""Two factor controls; original source classes and baseline remain unchanged."""
import torch
from readouts import DiagnosticReadout,FixedBag

class UniformBag(FixedBag):
    def forward(self,feats,c):
        # Registered q kept for exact initialization matching, explicitly frozen/unused.
        n=len(feats);A=torch.full((n,c.shape[1]),1/n,dtype=feats.dtype,device=feats.device)
        B=feats.mean(0,keepdim=True).expand(c.shape[1],-1).unsqueeze(0)
        return self.fcc(B).view(1,-1),A,B

class FactorReadout(DiagnosticReadout):
    def __init__(self,mode):
        assert mode in ['PATCH_MEAN','UNIFORM']
        super().__init__('CLS' if mode=='PATCH_MEAN' else 'MEAN_QUERY')
        self.mode=mode
        if mode=='UNIFORM':
            for branch in self.branches:
                replacement=UniformBag(768,4)
                replacement.load_state_dict(branch.bag.state_dict(),strict=True)
                replacement.q.requires_grad_(False);branch.bag=replacement
    def forward(self,batch):
        if self.mode=='UNIFORM':return super().forward(batch)
        db=[];dm=[]
        for i,(cfp,octs) in enumerate(zip(batch['CFP_patch'],batch['OCT_patches'])):
            f=self.branches[0](cfp.detach().mean(0))
            o=self.branches[1](torch.stack([x.detach().mean(0) for x in octs]).mean(0))
            r=batch['route'][i].detach()
            db.append(r[0]*f[0]+r[1]*o[0]);dm.append(r[0]*f[1]+r[1]*o[1])
        db=torch.stack(db);dm=torch.stack(dm);base=batch['baseline_logits'].detach()
        return dict(bag=base+db,aux=base+dm,evaluation=base+(db+dm)*0.5,bag_increment=db,aux_increment=dm)
