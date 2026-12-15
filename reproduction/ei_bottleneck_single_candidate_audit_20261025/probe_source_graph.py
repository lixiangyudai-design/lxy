"""CPU connectivity probe of actual EIFusion/ProcessorEI, with toy encoders.

This is not pretrained EI inference and its norms are not clinical measurements.
No optimizer is constructed; ProcessorEI.fit is intercepted at _backward before
any step call. Historical real-model gradients are audited separately.
"""
from pathlib import Path
import ast, copy, hashlib, importlib.util, json, types
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def load(name, relative):
    spec=importlib.util.spec_from_file_location(name,ROOT/relative)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

fusion=load('audit_ei_fusion','nets/ei_fusion.py')
base=load('audit_base_net','nets/base_net.py')
# Avoid importing model factories/backbones or constructing any optimizer.
tree=ast.parse((ROOT/'nets/processor.py').read_text(encoding='utf-8'))
tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='optimizer')]
ns={'__name__':'audit_processor'}
exec(compile(ast.fix_missing_locations(tree),str(ROOT/'nets/processor.py'),'exec'),ns)
tp=json.loads((ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json').read_text())['training_params']

class Mixer(nn.Module):
    def __init__(self,d):
        super().__init__();self.mix=nn.Linear(d,d)
    def forward(self,x):
        return x+self.mix(x.mean(dim=1,keepdim=True))

class ToyVision(nn.Module):
    def __init__(self,d):
        super().__init__();self.encoder=nn.Linear(3,d)
        self.cls_token=nn.Parameter(torch.randn(1,1,d))
        self.blocks=nn.ModuleList([Mixer(d)])
        self.norm=nn.LayerNorm(d)
    def prepare_tokens_with_masks(self,x):
        z=self.encoder(x.mean(dim=(-1,-2)))
        return torch.cat([self.cls_token.expand(x.shape[0],1,-1),z[:,None].expand(-1,4,-1)],dim=1)
    def forward_features(self,x):
        z=self.prepare_tokens_with_masks(x)
        for block in self.blocks:z=block(z)
        z=self.norm(z)
        return {'x_norm_clstoken':z[:,0],'x_norm_regtokens':z[:,1:1],'x_norm_patchtokens':z[:,1:]}

class StoppedBeforeBackward(Exception):pass
class NoOptimizer:
    def __init__(self,model):self.model=model
    def z_grad(self):self.model.zero_grad(set_to_none=True)
    def g_step(self):raise AssertionError('FORBIDDEN: optimizer step reached')
    def update_lr(self):raise AssertionError('FORBIDDEN: scheduler reached')

def state_digest(model):
    h=hashlib.sha256()
    for n,v in model.state_dict().items():h.update(n.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def group(n):
    if n.startswith('route.'):return 'route'
    if n.startswith('projs_cls.'):return 'cross_modal_projection'
    stage='first' if n.startswith('first_backbones.') else 'second'
    return stage+('_head' if '.fc.' in n else '_encoder')

torch.set_num_threads(2)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(20261025)
    d=8
    first={str(k):base.BaseNetWithFC(ToyVision(d),d,4,'dinov2_b') for k in (0,1)}
    second={str(k):base.BaseNetWithFC(ToyVision(d),d,4,'dinov2_b') for k in (0,1)}
    model=fusion.EIFusion(4,d,{'0':'dinov2_b','1':'dinov2_b'},first,second,route_sup='ce').double()
    before=state_digest(model)
    proc=ns['ProcessorEI'](model,copy.deepcopy(tp),training=False)
    proc.crit=nn.CrossEntropyLoss();proc.target_dtype=torch.DoubleTensor
    # Processor casts labels using target_dtype; CE requires LongTensor.
    proc.target_dtype=torch.LongTensor
    proc.opt=NoOptimizer(model)
    captured={}
    def hook(module,args,result):captured['outputs']=result
    handle=model.register_forward_hook(hook)
    def intercept(loss):captured['total']=loss;raise StoppedBeforeBackward()
    proc._backward=intercept
    # fit converts inputs to float32, so use float32 for the real processor path.
    model.float();before=state_digest(model)
    xs={m:torch.randn(8,1,3,4,4) for m in (0,1)};y=torch.arange(8)%4
    try:proc.fit(xs,y,device=['cpu'])
    except StoppedBeforeBackward:pass
    else:raise AssertionError('Expected interception before optimizer call')
    handle.remove()
    scores,fs,ss,w=captured['outputs']
    target=torch.argmin(torch.stack([F.cross_entropy(ss[m],y,reduction='none') for m in (0,1)])*torch.tensor(tp['prior_gaps'])[:,None],dim=0).detach()
    losses={'final_fusion_CE':F.cross_entropy(scores,y)*tp['mm_loss_weight'],
        'first_CFP_aux':F.cross_entropy(fs[0],y)*tp['first_single_loss_weight'],
        'first_OCT_aux':F.cross_entropy(fs[1],y)*tp['first_single_loss_weight'],
        'second_CFP_aux':F.cross_entropy(ss[0],y)*tp['second_single_loss_weight'],
        'second_OCT_aux':F.cross_entropy(ss[1],y)*tp['second_single_loss_weight'],
        'route_NLL':ns['route_supervision_loss'](w,target)*tp['route_sup_loss_weight']}
    manual=sum(losses.values());assert torch.allclose(manual,captured['total'],rtol=1e-6,atol=1e-7)
    # Hypothetical single change: retain route_feature.detach, remove only scores.detach.
    live=(torch.stack([ss[0],ss[1]],1)*w.unsqueeze(-1)).sum(1)
    assert torch.equal(live.detach(),scores.detach())
    losses['hypothetical_scores_detach_removed_CE']=F.cross_entropy(live,y)
    named=list(model.named_parameters());rows=[];by_loss={}
    for lname,loss in losses.items():
        grads=torch.autograd.grad(loss,[p for n,p in named],retain_graph=True,allow_unused=True)
        by_loss[lname]={}
        for category in sorted({group(n) for n,p in named}):
            selected=[(n,p,g) for (n,p),g in zip(named,grads) if group(n)==category]
            connected=[g for n,p,g in selected if g is not None]
            norm=float(torch.sqrt(sum((g.detach().double().square().sum() for g in connected),torch.tensor(0.,dtype=torch.float64))))
            item={'loss':lname,'parameter_group':category,'connected_tensors':len(connected),'total_tensors':len(selected),
                'gradient_norm':norm,'status':'CONNECTED' if connected else 'DISCONNECTED',
                'scope':'CPU actual EIFusion/ProcessorEI with toy encoders; NOT medical batch, NOT trained-checkpoint norm'}
            rows.append(item);by_loss[lname][category]=item
    for category in ('first_head','first_encoder','second_head','second_encoder','cross_modal_projection'):
        assert by_loss['final_fusion_CE'][category]['status']=='DISCONNECTED'
    assert by_loss['final_fusion_CE']['route']['gradient_norm']>0
    assert by_loss['route_NLL']['route']['gradient_norm']>0
    for category in ('second_head','second_encoder','cross_modal_projection','first_encoder'):
        assert by_loss['hypothetical_scores_detach_removed_CE'][category]['gradient_norm']>0
    for category in ('first_head',):
        assert by_loss['hypothetical_scores_detach_removed_CE'][category]['status']=='DISCONNECTED'
    captured['total'].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters()) and before==state_digest(model)
    result={'state':'passed','torch_version':torch.__version__,'device':'CPU','real_pretrained_checkpoint_loaded':False,
        'scope':'Actual local EIFusion.forward, BaseNetWithFC.forward and ProcessorEI.fit arithmetic; synthetic inputs and toy encoders, D=8.',
        'not_claimed':'No clinical gradient magnitudes, no real trained DINO gradients, no clinical model inference',
        'total_loss_matches_actual_ProcessorEI':True,'optimizer_constructed':False,'optimizer_step_calls':0,
        'state_unchanged':True,'gradients_cleared':True,'source_graph_rows':rows,
        'hypothetical_intervention':'only out_scores.detach removed in arithmetic; route_feature.detach retained; no model source altered'}
    with (OUT/'CPU计算图连通性核验.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='source_graph_rows'},ensure_ascii=False))
