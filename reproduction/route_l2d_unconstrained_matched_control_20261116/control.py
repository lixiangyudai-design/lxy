"""One matched200-step continuation. The only training toggle is projection OFF."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,time,traceback
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
import matched_snapshot as S

O=Path(__file__).resolve().parent
REF=O.parent/'route_l2d_decision_protection_run_20261115'
S.O=O

def main():
    start=time.perf_counter()
    reference=S.rj(REF/'protocol.json')
    for name,h in reference['script_SHA256'].items():S.reg(REF/name,h)
    old_done=S.rj(REF/'run/completed.json')
    S.reg(REF/'run/terminal0200.pt',old_done['checkpoint_SHA256'])
    S.reg(REF/'run/comparison_metrics.csv')
    S.reg(REF/'run/training_trace.csv')
    fork=S.rj(O/'snapshot_provenance.json')
    for name,h in fork['new_files_SHA256'].items():S.reg(O/name,h)
    c,t,fit,theta0,unused_constraints,unused_ids=S.sources()
    assert reference['train']==dict(warm_start='Saved R2 terminal0200',updates=200,seed=0,
        optimizer='Adam',lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=0.,moments='Fresh zero moments',
        objective='Unchanged R2 weighted softplus on109 rows82 IDs; original FP64 weights cast once toFP32')
    assert torch.__version__==old_done['CPU_torch_version']
    # Audit actual saved weights, not the filename alone.
    oldcp=torch.load(S.P/'run/R2_terminal0200.pt',map_location='cpu',weights_only=True)
    oldtheta=np.r_[oldcp['state_dict']['decision.weight'].numpy().reshape(-1),oldcp['state_dict']['decision.bias'].numpy()]
    assert np.array_equal(oldtheta,theta0)
    protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User continued the explicitly proposed same-budget no-projection control',
        matched_reference=str(REF),sole_training_difference='Decision protection projection OFF',
        train=reference['train'],input_dim=8,parameters=9,rows=109,unique_fit_IDs=82,
        action=reference['action'],projection=False,LP_calls=0,QP_calls=0,
        no_new_loss=True,no_new_weights=True,no_threshold_or_seed_search=True,
        terminal_evaluation='One terminal only after sealing checkpoint; original protection contract plus R2 retention unchanged',
        internal122='Repeatedly used development split, not independent generalization',
        stops=['Nonfinite loss/gradient/parameters','Missing or zero gradient','First-step native update differs from reference','Source changed'],
        no_original_model_forward=True,no_GPU=True,no_DEV79=True,no_Test=True,no_auto_followup=True,
        source_SHA256={str(p):h for p,h in S.READS.items()},
        script_SHA256={n:S.sha(O/n) for n in ['control.py','matched_snapshot.py','decision_projection.py','single_label_metrics.py']})
    S.wj('protocol.json',protocol)
    R=O/'run';R.mkdir(exist_ok=False)
    S.wj('run/started.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),updates=200,new_runs=1,
        protocol_SHA256=S.sha(O/'protocol.json'),projection=False))
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    theta=torch.nn.Parameter(torch.tensor(theta0.copy(),dtype=torch.float32))
    x=torch.tensor(t['R2_inputs'].copy(),dtype=torch.float32)
    y=torch.tensor(t['R2_gains'].copy(),dtype=torch.float32)
    w=torch.tensor(t['R2_weights'].copy(),dtype=torch.float32)
    opt=torch.optim.Adam([theta],lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    ref_first=S.rc(REF/'run/training_trace.csv')[0]
    trace=[]
    for k in range(1,201):
        before=theta.detach().numpy().copy();opt.zero_grad(set_to_none=True)
        loss=(w*F.softplus(-y*F.linear(x,theta[:8].reshape(1,8),theta[8:]).reshape(-1))).sum()
        assert torch.isfinite(loss),'NONFINITE_LOSS'
        loss.backward();assert theta.grad is not None and torch.isfinite(theta.grad).all(),'MISSING_OR_NONFINITE_GRADIENT'
        gradient=theta.grad.detach().numpy().copy();gn=float(np.linalg.norm(gradient));assert gn>0,'ZERO_GRADIENT'
        if k==1:
            assert float(loss.detach())==float(ref_first['loss_before'])
            assert gn==float(ref_first['gradient_norm'])
        opt.step();assert torch.isfinite(theta).all(),'NONFINITE_PARAMETER'
        after=theta.detach().numpy().copy();delta=after.astype(float)-before.astype(float)
        if k==1:
            assert float(np.linalg.norm(delta))==float(ref_first['native_proposal_delta_L2'])
            S.wj('run/matched_first_step_receipt.json',dict(initial_parameters_bitwise_same=True,
                first_loss_exact_same=True,first_gradient_norm_exact_same=True,first_Adam_delta_norm_exact_same=True,
                optimizer_precision_runtime_same=True,only_projection_removed=True))
        opt.zero_grad(set_to_none=True)
        trace.append(dict(step=k,loss_before=float(loss.detach()),gradient_norm=gn,
            delta_L2=float(np.linalg.norm(delta)),delta_Linf=float(np.max(np.abs(delta))),parameter_Linf=float(np.max(np.abs(after)))))
        if k%50==0:print(json.dumps(dict(step=k,loss=trace[-1]['loss_before'])),flush=True)
    assert theta.grad is None
    S.unchanged()
    cp=R/'terminal0200.pt'
    torch.save(dict(state_dict={'decision.weight':theta[:8].detach().clone().reshape(1,8),
        'decision.bias':theta[8:].detach().clone()},optimizer_state=opt.state_dict(),updates=200,
        warm_start_SHA256=S.sha(S.P/'run/R2_terminal0200.pt'),protocol_SHA256=S.sha(O/'protocol.json'),projection=False),cp)
    S.wc('run/parameters.csv',[dict(name='decision.weight' if i<8 else 'decision.bias',index=i if i<8 else 0,value=float(v)) for i,v in enumerate(theta.detach().numpy())])
    S.wc('run/training_trace.csv',trace)
    S.wj('run/terminal_sealed.json',dict(checkpoint_SHA256=S.sha(cp),updates=200,
        internal_arrays_opened_before_sealing=False,sealed_utc=datetime.now(timezone.utc).isoformat()))
    S.evaluate_terminal(c,theta.detach().numpy().copy())
    S.manifest('run/source_manifest.csv')
    S.wj('run/completed.json',dict(state='COMPLETE_ONE_MATCHED_UNCONSTRAINED_CONTROL',updates=200,new_fits=1,
        checkpoint_SHA256=S.sha(cp),elapsed_seconds=time.perf_counter()-start,source_hashes_unchanged=True,
        original_model_forward=0,LP_calls=0,QP_calls=0,GPU=False,DEV79=False,Test=False,no_auto_followup=True))

if __name__=='__main__':
    try:main()
    except Exception:
        p=O/'run/failure.json'
        if not p.parent.exists():p=O/'preflight_failure.json'
        if not p.exists():
            with p.open('x',encoding='utf-8') as f:json.dump(dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()),f,indent=2)
        raise
