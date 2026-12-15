"""Frozen validation-logit gradient diagnostic; no optimization or model selection."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'reproduction/mS2_audit_20261019'
OUT=AUDIT/'case_audit/gate_gradient_diagnostic.json'
CLASSES=['no_amd','dry_amd','pcv','wet_amd']
torch.set_num_threads(1)

def main():
    assert not OUT.exists()
    config=json.loads((ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json').read_text(encoding='utf-8-sig'))['training_params']
    assert config['prior_gaps']==[1,.001] and config['route_sup_loss_weight']==.1
    diagnostics=json.loads((AUDIT/'diagnostics.json').read_text(encoding='utf-8-sig'))
    assert all(r['val']['diagnostic_prior_weights']==config['prior_gaps'] for r in diagnostics['runs'] if r['arm']=='baseline_cosine_nll')
    records=[]
    for seed in range(3):
        path=AUDIT/f'baseline_cosine_nll_seed{seed}_val_raw.npz'
        with np.load(path) as a:
            y=torch.tensor(a['labels'],dtype=torch.long)
            branches=torch.tensor(np.stack([a['cfp_second_logits'],a['oct_second_logits']],axis=1),dtype=torch.float64)
            archived=torch.tensor(a['gate_weights'],dtype=torch.float64)
            raw=torch.tensor(a['fused_logits'],dtype=torch.float64)
            ids=a['ids'].tolist()
        assert archived.shape==(79,2) and torch.all(archived>0)
        p=archived/archived.sum(1,keepdim=True)
        z=p.log().detach().requires_grad_(True)
        route=z.softmax(1)
        assert torch.allclose(route,p,atol=1e-14,rtol=1e-14)
        fused=(route.unsqueeze(-1)*branches).sum(1)
        ce=F.cross_entropy(fused,y,reduction='none')
        branch_ce=torch.stack([F.cross_entropy(branches[:,k],y,reduction='none') for k in range(2)],dim=1)
        target=(branch_ce*torch.tensor([1.,.001],dtype=torch.float64)).argmin(1)
        nll=F.nll_loss(torch.log(route+1e-8),target,reduction='none')
        legacy=F.cross_entropy(route,target,reduction='none')
        g_ce=torch.autograd.grad(ce.sum(),z,retain_graph=True)[0]
        g_nll=torch.autograd.grad(nll.sum(),z,retain_graph=True)[0]
        g_legacy=torch.autograd.grad(legacy.sum(),z)[0]
        # Independent analytic derivative with respect to OCT-vs-CFP router logit.
        residual=fused.softmax(1)-F.one_hot(y,4)
        analytic=route[:,0]*route[:,1]*((branches[:,1]-branches[:,0])*residual).sum(1)
        assert torch.allclose(g_ce[:,1],analytic,atol=1e-12,rtol=1e-10)
        target_p=route.detach().gather(1,target[:,None]).squeeze(1)
        analytic_nll=(route.detach()[:,1]-(target==1).to(torch.float64))*target_p/(target_p+1e-8)
        assert torch.allclose(g_nll[:,1],analytic_nll,atol=1e-12,rtol=1e-10)
        assert all(torch.isfinite(g).all() for g in [g_ce,g_nll,g_legacy])
        norm=g_ce.norm(dim=1); viable=norm>1e-12
        arms={}
        for label,g,weight in [('nll_0.1',g_nll,.1),('nll_0.05',g_nll,.05),('legacy_ce_0.1',g_legacy,.1)]:
            w=g*weight
            def stats(mask):
                dot=(g_ce*w).sum(1)
                active=mask&viable
                ratios=(w.norm(dim=1)[active]/norm[active]).detach().numpy()
                # Per-case logit-space direction, not aggregate router-parameter gradients.
                overrides=((g_ce*(g_ce+w)).sum(1)<0)&active
                return dict(cases=int(mask.sum()),nonzero_classification_gradient_cases=int(active.sum()),
                    prior_opposes_classification_cases=int(((dot<0)&active).sum()),
                    prior_overrides_classification_direction_cases=int(overrides.sum()),
                    median_prior_to_classification_gradient_norm_ratio=float(np.median(ratios)) if len(ratios) else None,
                    p90_prior_to_classification_gradient_norm_ratio=float(np.quantile(ratios,.9)) if len(ratios) else None)
            allmask=torch.ones(len(y),dtype=torch.bool)
            arms[label]={'all':stats(allmask),'by_class':{c:stats(y==k) for k,c in enumerate(CLASSES)}}
        records.append(dict(seed=seed,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            normalized_route_max_abs_change=float((p-archived).abs().max()),
            reconstructed_fused_max_abs_change=float((fused.detach()-raw).abs().max()),
            reconstructed_vs_archived_argmax_changes=int((fused.argmax(1)!=raw.argmax(1)).sum()),
            oct_prior_target_fraction=float((target==1).to(torch.float64).mean()),
            analytic_gradient_checks_passed=True,arms=arms,
            cases=[dict(id=ids[i],y=int(y[i]),prior_target=int(target[i]),
                        dCE_dOCTlogit=float(g_ce[i,1]),dNLL_dOCTlogit=float(g_nll[i,1]),
                        dLegacyCE_dOCTlogit=float(g_legacy[i,1])) for i in range(len(y))]))
    result=dict(scope='Validation-only frozen cached logits; single main agent, serial CPU; no optimizer, fitting, new inference, test labels, or checkpoint selection',
        reference_prior=[1,.001],source='nets/processor.py: route_supervision_loss and route_target; nets/ei_fusion.py: detached router inputs and branch logits',
        precision='float64 diagnostic; normalize cached BF16 gate weights before softmax reconstruction',
        limitations=['Local gradients at frozen validation points are not full training trajectories.',
                     'Gradients are with respect to per-case router logits, not summed parameter gradients; shared router features can change aggregate directions.',
                     'Normalization and float64 interpolation do not exactly reproduce BF16 arithmetic; deviations are explicitly recorded.',
                     'Changing weight from .1 to .05 halves only this prior gradient; it does not establish improved validation or test mS2.',
                     'No clinical causal attribution or statistical independence is inferred from repeated seeds.'],runs=records)
    OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    for r in records:print(json.dumps({'seed':r['seed'],'reconstruction_argmax_changes':r['reconstructed_vs_archived_argmax_changes'],
        'arms':{k:v['all'] for k,v in r['arms'].items()}}))

if __name__=='__main__':main()
