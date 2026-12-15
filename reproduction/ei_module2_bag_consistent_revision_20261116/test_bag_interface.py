"""CPU synthetic invariants and zero-update gradients; no real data/model."""
from pathlib import Path
import sys,json,unittest,hashlib,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]))
from bag_data import BagBatch,RecordOCTBags,collate_bags
from bag_forward import BagMeanForward,original_ei_loss_parts

class First(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key;self.linear=nn.Linear(4,4);self.fc=nn.Linear(4,4)
    def forward(self,x):
        h=self.linear(x[self.key][:,0].flatten(1));return self.fc(h),h[:,None]
class Second(nn.Module):
    def __init__(self):
        super().__init__();self.linear=nn.Linear(4,4);self.backbone=nn.Module();self.backbone.norm=nn.LayerNorm(4);self.fc=nn.Linear(4,4)
class ToyEI(nn.Module):
    def __init__(self):
        super().__init__();self.first_backbones=nn.ModuleDict({str(k):First(k) for k in [0,1]});self.second_backbones=nn.ModuleDict({str(k):Second() for k in [0,1]});self.projs_cls=nn.ModuleDict({'0_1':nn.Linear(4,4),'1_0':nn.Linear(4,4)});self.route=nn.Linear(8,2)
    def forward(self,x):
        fs={};h={};ss={};features={}
        for m in [0,1]:fs[m],h[m]=self.first_backbones[str(m)]({m:x[m]})
        for m in [0,1]:
            prompt=self.projs_cls[f'{m}_{1-m}'](h[1-m]);module=self.second_backbones[str(m)]
            v=module.linear(x[m][:,0].flatten(1))+prompt[:,0]
            tokens=module.backbone.norm(torch.stack([v,v*.3],1));features[m]=tokens[:,0];ss[m]=module.fc(features[m])
        weights=self.route(torch.cat([features[0],features[1]],1).detach()).softmax(1)
        fused=(torch.stack([ss[0],ss[1]],1).detach()*weights[:,:,None]).sum(1)
        return fused,fs,ss,weights

def statehash(model):
    return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
def makebatch(counts=(1,2,3),requires_grad=False):
    bags=tuple(torch.randn(k,4,1,1,requires_grad=requires_grad) for k in counts)
    return BagBatch(tuple('record'+str(i) for i in range(len(counts))),{0:torch.randn(len(counts),1,4,1,1),1:torch.stack([b[0] for b in bags])[:,None]},bags,torch.tensor([i%4 for i in range(len(counts))]),tuple(tuple('instance'+str(j) for j in range(k)) for k in counts),tuple(0 for k in counts))

class Tests(unittest.TestCase):
    def setUp(self):torch.manual_seed(11)
    def test_single_exact_and_no_parameter_growth(self):
        model=ToyEI().eval();before=statehash(model);b=makebatch();wrap=BagMeanForward(model)
        expected=model(b.anchors);actual=wrap(b,mode='single')
        self.assertTrue(torch.equal(expected[0],actual[0]));self.assertEqual(sum(p.numel() for p in model.parameters()),sum(p.numel() for p in wrap.parameters()));self.assertEqual(statehash(model),before)
    def test_manual_ragged_mean_and_K1_identity(self):
        model=ToyEI().eval();wrap=BagMeanForward(model);b=makebatch()
        base=wrap(b,mode='single');out,d=wrap(b,return_details=True)
        for i,bag in enumerate(d['OCT_CLS_bags']):self.assertTrue(torch.equal(bag.mean(0),d['pooled_OCT_CLS'][i]))
        self.assertEqual(d['candidate_mask'].tolist(),[[True,False,False],[True,True,False],[True,True,True]])
        self.assertTrue(torch.equal(base[0][0],out[0][0]));self.assertTrue(torch.equal(model.second_backbones['1'].fc(d['pooled_OCT_CLS']),out[2][1]))
        self.assertFalse(wrap._active);self.assertEqual(len(model.second_backbones['1'].backbone.norm._forward_hooks),0)
    def test_all_valid_instances_get_aux_gradient_and_fusion_keeps_detach(self):
        model=ToyEI().eval();b=makebatch(requires_grad=True);before=statehash(model);wrap=BagMeanForward(model)
        out=wrap(b);aux=F.cross_entropy(out[2][1],b.labels)
        grads=torch.autograd.grad(aux,b.oct_bags,retain_graph=True)
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all());self.assertTrue((grad.flatten(1).norm(dim=1)>0).all())
        fg=torch.autograd.grad(F.cross_entropy(out[0],b.labels),b.oct_bags,allow_unused=True)
        self.assertTrue(all(g is None for g in fg));self.assertTrue(all(p.grad is None for p in model.parameters()));self.assertEqual(statehash(model),before)
    def test_original_loss_arithmetic(self):
        model=ToyEI().eval();b=makebatch();out=BagMeanForward(model)(b)
        cfg=dict(mm_loss_weight=1,first_single_loss_weight=.3,second_single_loss_weight=1,route_sup='ce',score_sup=True,prior_gaps=[1,.001],route_sup_loss_weight=.1)
        parts=original_ei_loss_parts(out,b.labels,cfg)
        target=(torch.stack([F.cross_entropy(out[2][m],b.labels,reduction='none') for m in [0,1]])*torch.tensor([1,.001])[:,None]).argmin(0)
        expected=F.cross_entropy(out[0],b.labels)+sum(F.cross_entropy(out[1][m],b.labels)*.3+F.cross_entropy(out[2][m],b.labels) for m in [0,1])+F.nll_loss(torch.log(out[3]+1e-8),target)*.1
        self.assertTrue(torch.allclose(sum(parts.values()),expected,rtol=0,atol=1e-7))
    def test_legacy_median_guard_and_no_hook_leak(self):
        model=ToyEI().eval();wrap=BagMeanForward(model);b=makebatch()
        with self.assertRaises(RuntimeError):wrap(b,mode='legacy_median_eval_only')
        self.assertFalse(wrap._active);self.assertEqual(len(model.first_backbones['1']._forward_pre_hooks),0)
        with torch.inference_mode():
            mean=wrap(b);median=wrap(b,mode='legacy_median_eval_only')
            self.assertTrue(torch.equal(mean[0][:2],median[0][:2]))
    def test_bad_anchor_and_stochastic_mode_stop(self):
        model=ToyEI().eval();wrap=BagMeanForward(model);b=makebatch();b.anchors[1]=b.anchors[1]+1
        with self.assertRaises(ValueError):wrap(b)
        model.train()
        with self.assertRaises(RuntimeError):wrap(makebatch())
    def test_dataset_keeps_original_anchor_and_all_candidates(self):
        class Fake:
            modality_idx=[0,1];img_root=str(HERE/'synthetic_not_on_disk');train=True
            lst=[('cfp.jpg,oct_2.jpg oct_0.jpg oct_1.jpg','pcv')]
            def get_img_paths(self,rid):return {0:[str(Path(self.img_root)/'cfp.jpg')],1:[str(Path(self.img_root)/'oct_1.jpg')]}
            def aug_img(self,img,m):return img.transpose(2,0,1)
            def get_gt(self,labels):return 2
        def decode(path):return np.full((2,2,3),len(str(path)),dtype=np.float32)
        data=RecordOCTBags(Fake(),read_image=decode);b=collate_bags([data[0]])
        self.assertEqual(b.counts,(3,));self.assertEqual(b.anchor_indices,(1,));self.assertEqual(b.oct_paths[0],('oct_0.jpg','oct_1.jpg','oct_2.jpg'));self.assertTrue(torch.equal(b.anchors[1][0,0],b.oct_bags[0][1]));self.assertEqual(b.to('cpu').labels.tolist(),[2])

if __name__=='__main__':
    torch.set_num_threads(1)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    receipt=dict(state='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),synthetic_CPU_only=True,real_data_read=False,real_EI_backward=False,optimizer_steps=0,torch_version=torch.__version__)
    with (HERE/'synthetic_test_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    sys.exit(0 if result.wasSuccessful() else 1)
