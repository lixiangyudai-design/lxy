"""Same frozen prefinal capture and differentiable replay as audited CMSA probe."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from integration_helpers import controlled_readout,frozen_forward
from median_readout import CenteredMedianEvidence

def exact(x,y,name):
 if not torch.equal(x,y):raise AssertionError(name+':max_abs='+str(float((x.float()-y.float()).abs().max())))

class ReplayEngine:
 def __init__(self,model,operator):
  self.model=model;self.op=operator;self.median=CenteredMedianEvidence().cuda().eval();self.cap={'tokens':{},'norms':{}};self.hooks=[]
  self.capture_enabled=True
  # Hooks must not retain training graphs when replaying the same last block.
  for key in ['0','1']:
   bb=model.second_backbones[key].backbone
   def pre(m,args,key=key):
    if self.capture_enabled:self.cap['tokens'][key]=args[0].detach().clone()
   def post(m,args,out,key=key):
    if self.capture_enabled:self.cap['norms'][key]=out.detach().clone()
   self.hooks.extend([bb.blocks[-1].register_forward_pre_hook(pre),bb.norm.register_forward_hook(post)])

 def close(self):
  for h in self.hooks:h.remove()

 def capture(self,loader,ids,xs):
  self.capture_enabled=True;rows=[];model=self.model
  x={k:v.float().contiguous().cuda() for k,v in xs.items()};paths=[sorted(r.split(',')[1].split()) for r in ids]
  with controlled_readout(model) as ctx:
   base,cls,pr=frozen_forward(model,x,ctx);fixed=self.cap['tokens']['0'].clone();prompts=pr
   first_scores={k:v for k,v in base[1].items()}
   for slot in range(max(map(len,paths))):
    if slot==0:res=base;sc=cls
    else:
     from data.dataset import read_rgb_image
     views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(p[slot] if slot<len(p) else p[0])),1)[None] for p in paths]
     view=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert view.stride()==x[1].stride()
     res,sc,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1]);exact(self.cap['tokens']['0'],fixed,'fixed CFP token')
     assert all(torch.equal(pr[k],prompts[k]) for k in pr)
    rows.append(dict(F=self.cap['tokens']['0'],O=self.cap['tokens']['1'],normF=self.cap['norms']['0'],normO=self.cap['norms']['1'],clsF=sc['0'],clsO=sc['1'],scoreF=res[2][0],scoreO=res[2][1]))
  self.capture_enabled=False
  # Outside inference_mode during training: constants are ordinary tensors.
  return [{k:v.detach().clone() for k,v in row.items()} for row in rows],paths,{k:v.detach().clone() for k,v in first_scores.items()}

 def replay(self,tokens,key):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   bb=self.model.second_backbones[key].backbone;n=bb.norm(bb.blocks[-1](tokens));a=n.reshape(len(n),1,*n.shape[1:]).mean(1);h=a[:,0];s=self.model.second_backbones[key].fc(h)
  return h,s,n

 def pooled(self,hf,ho,nf,no):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   fc=nf.clone();oc=no.clone();fc[:,0]=hf.to(fc.dtype);oc[:,0]=ho.to(oc.dtype)
   fc=fc.reshape(len(fc),1,*fc.shape[1:]).mean(1);oc=oc.reshape(len(oc),1,*oc.shape[1:]).mean(1)
   sf=self.model.second_backbones['0'].fc(fc[:,0]);so=self.model.second_backbones['1'].fc(oc[:,0]);rin=torch.cat([fc[:,:1].mean(1),oc[:,:1].mean(1)],1).detach();g=torch.softmax(self.model.route(rin),1)
   mean=(torch.stack([sf,so],1).detach()*g.unsqueeze(-1)).sum(1)
  return dict(CFP=sf,OCT=so,route=g,mean=mean)

 def forward(self,rows,paths,strict_zero=False):
  bags=[[] for _ in paths];scorebags=[[] for _ in paths];Fh=Fn=On=None
  for slot,row in enumerate(rows):
   with torch.autocast('cuda',enabled=False):o,f=self.op(row['O'].float(),rows[0]['F'].float())
   o=o.to(row['O'].dtype);f=f.to(row['F'].dtype)
   if strict_zero:exact(o,row['O'],'zero OCT tokens');exact(f,row['F'],'zero CFP tokens')
   oh,os,on=self.replay(o,'1')
   if strict_zero:exact(oh,row['clsO'],'zero OCT CLS');exact(os,row['scoreO'],'zero OCT head')
   if slot==0:
    Fh,fs,Fn=self.replay(f,'0');On=on
    if strict_zero:exact(Fh,row['clsF'],'zero CFP CLS');exact(fs,row['scoreF'],'zero CFP head')
   for j,p in enumerate(paths):
    if slot<len(p):bags[j].append(oh[j]);scorebags[j].append(os[j].float())
  ho=torch.stack([torch.stack(b).mean(0) for b in bags]);out=self.pooled(Fh,ho,Fn,On)
  corrected=self.median(out['OCT'],[torch.stack(b) for b in scorebags]);out['median']=(torch.stack([out['CFP'].float(),corrected],1).detach()*out['route'].unsqueeze(-1)).sum(1)
  out['fusion_for_loss']=(torch.stack([out['CFP'].float(),corrected],1)*out['route'].detach().unsqueeze(-1)).sum(1)
  exact(out['fusion_for_loss'],out['median'],'loss bypass preserves forward logits')
  out['counts']=list(map(len,paths));return out

 def loss(self,out,first_scores,labels,tp):
  from nets.processor import route_supervision_loss
  with torch.autocast('cuda',enabled=False):
   terms=dict(fusion=F.cross_entropy(out['median'].float(),labels),CFP_aux=F.cross_entropy(out['CFP'].float(),labels),OCT_aux=F.cross_entropy(out['OCT'].float(),labels),first_aux=sum(F.cross_entropy(v.float(),labels) for v in first_scores.values()))
   perf=torch.stack([F.cross_entropy(out[k].float(),labels,reduction='none') for k in ['CFP','OCT']],0)*torch.tensor(tp['prior_gaps'],device='cuda')[:,None]
   target=perf.argmin(0).detach();terms['router']=route_supervision_loss(out['route'],target,tp.get('route_loss_impl','nll'))
   terms['total']=tp['mm_loss_weight']*terms['fusion']+tp['first_single_loss_weight']*terms['first_aux']+tp['second_single_loss_weight']*(terms['CFP_aux']+terms['OCT_aux'])+tp['route_sup_loss_weight']*terms['router']
  assert not terms['fusion'].requires_grad and not terms['router'].requires_grad and not terms['first_aux'].requires_grad
  return terms

 def teacher(self,rows,paths):
  # Current frozen EI+MSRA+mean+centered-median teacher, same actual inputs.
  with torch.no_grad():
   h=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(p))]).mean(0) for j,p in enumerate(paths)])
   out=self.pooled(rows[0]['clsF'],h,rows[0]['normF'],rows[0]['normO'])
   bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(p))]) for j,p in enumerate(paths)]
   corrected=self.median(out['OCT'],bags)
   return (torch.stack([out['CFP'].float(),corrected],1)*out['route'].unsqueeze(-1)).sum(1).detach()
