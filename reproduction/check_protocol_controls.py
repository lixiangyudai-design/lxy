"""Meaningful loss/gradient and scheduler-momentum checks for protocol controls."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from nets.processor import route_supervision_loss
from nets.optimizer import Optimizer

def check_loss():
    target=torch.tensor([0,1,1])
    checks=[]
    for impl in ['nll','legacy_ce_on_probs']:
        logits=torch.tensor([[2.,-1.],[-.5,1.25],[0.,0.]],dtype=torch.float64,requires_grad=True)
        probs=logits.softmax(1)
        actual=route_supervision_loss(probs,target,impl)
        expected=F.nll_loss(torch.log(probs+1e-8),target) if impl=='nll' else F.cross_entropy(probs,target)
        ag=torch.autograd.grad(actual,logits,retain_graph=True)[0]
        eg=torch.autograd.grad(expected,logits)[0]
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(ag,eg,rtol=0,atol=0)
        assert torch.isfinite(ag).all() and ag.abs().sum()>0
        checks.append({'implementation':impl,'loss':actual.item(),'gradient':ag.tolist(),'exact_reference_match':True})
    assert checks[0]['loss']!=checks[1]['loss']
    try:route_supervision_loss(probs,target,'invalid')
    except ValueError:pass
    else:raise AssertionError('Invalid mode accepted')
    return checks

def check_schedulers():
    results={}
    for name in ['CosineWithWarmup','CyclicLR']:
        layer=torch.nn.Linear(2,2)
        tp={'lr':.001 if name=='CosineWithWarmup' else 1e-5,'weight_decay':1e-4,'optimizer':'SGD','momentum':.95,
            'lr_schedule':name,'inter_val':147,'schedule_params':{'warmup_epochs':1,'total_epochs':50,'eta_min':1e-7} if name=='CosineWithWarmup' else {'base_lr':1e-5,'max_lr':.001,'scale_fn':.8}}
        opt=Optimizer([layer],tp);trace=[]
        for step in range(1177):
            if step in [0,1,147,588,1176]:
                trace.append({'optimizer_steps':step,'lr':opt.get_lr(),'momentum':opt.optim.param_groups[0]['momentum']})
            if step<1176:opt.g_step();opt.update_lr()
        results[name]=trace
        if name=='CyclicLR':
            assert trace[0]['momentum']==.9
            assert abs(trace[3]['lr']-.001)<1e-12 and abs(trace[3]['momentum']-.8)<1e-12
        else:assert all(t['momentum']==.95 for t in trace)
    return results

if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps({'passed':True,'loss_checks':check_loss(),'scheduler_actual_traces':check_schedulers()},indent=2))
