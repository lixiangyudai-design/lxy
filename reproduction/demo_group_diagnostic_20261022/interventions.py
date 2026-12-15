"""Fixed read-only feature/gate counterfactuals; no learned or new gate module."""
import torch
GROUPS=('cfp','oct','joint')
CONDITIONS=('original','drop_cfp','drop_oct','drop_joint','only_cfp','only_oct','only_joint',
    'zero_all','gate_uniform','gate_global_mean','gate_swap_cfp_oct','gate_swap_cfp_joint',
    'gate_swap_oct_joint','gate_onehot_cfp','gate_onehot_oct','gate_onehot_joint')

def inputs(experts,gates,weighted,global_mean):
    """Return B,3,64 weighted expert inputs immediately before frozen neck BN.

    Feature masks preserve original other groups and gates, without renormalization.
    Gate-only interventions preserve all expert outputs and change only weights.
    """
    assert experts.ndim==3 and experts.shape[1:]==(3,64)
    assert gates.shape==experts.shape[:2] and weighted.shape==experts.shape
    out={'original':(weighted.clone(),gates.clone())}
    for i,name in enumerate(GROUPS):
        x=weighted.clone();x[:,i]=0;out['drop_'+name]=(x,gates.clone())
        x=torch.zeros_like(weighted);x[:,i]=weighted[:,i];out['only_'+name]=(x,gates.clone())
    out['zero_all']=(torch.zeros_like(weighted),gates.clone())
    alternatives={'gate_uniform':torch.full_like(gates,1/3),
        'gate_global_mean':global_mean.to(gates).reshape(1,3).expand_as(gates),
        'gate_swap_cfp_oct':gates[:,[1,0,2]],'gate_swap_cfp_joint':gates[:,[2,1,0]],
        'gate_swap_oct_joint':gates[:,[0,2,1]]}
    for i,name in enumerate(GROUPS):
        g=torch.zeros_like(gates);g[:,i]=1;alternatives['gate_onehot_'+name]=g
    for name,g in alternatives.items():out[name]=(experts*g.unsqueeze(-1),g)
    assert set(out)==set(CONDITIONS)
    return out
