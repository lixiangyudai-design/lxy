"""Label-free frozen8 inference. No training, loss, optimizer or new statistics."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from route_residual import RouteConditionedResidual,apply_route_residual
from matched_readout import MatchedContextReadout
from selector import FixedActionSelector
from candidate_input import raw_view,normalize
HERE=Path(__file__).resolve().parent
def load_npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def tt(a):return torch.from_numpy(a.copy())
def model(cls,p):
    m=cls().float().eval();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state_dict'])
    m.requires_grad_(False);return m
def state(m):
    return {k:hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k,v in m.state_dict().items()}
@torch.inference_mode()
def infer(on,off,partitions=None):
    """Inputs are arrays, labels are unused. Each partition is a fixed evaluation batch."""
    for key in ['ids','counts','offsets','OCT_paths']:assert np.array_equal(on[key],off[key]),key
    n=len(on['ids']);partitions=[np.arange(n)] if partitions is None else partitions
    assert sorted(np.concatenate(partitions).tolist())==list(range(n))
    outputs={};details={}
    for a in [0,1]:
        z=on if a else off
        for b in [0,1]:
            f=z['CFP_logits'] if b else z['single_CFP_logits'];o=z['corrected_OCT_logits'] if b else z['single_OCT_logits'];g=z['route'] if b else z['single_route']
            base=z['baseline_logits'] if b else z['single_logits'];arm=f'M{a}{b}1';folder=HERE/'bundles'/arm
            assert np.array_equal((np.stack((f,o),1)*g[:,:,None]).sum(1,dtype=np.float32),base)
            outputs[f'M{a}{b}0']=base.copy()
            anchor=model(RouteConditionedResidual,folder/'anchor.pt');raw=model(MatchedContextReadout,folder/'RAW.pt');sel=model(FixedActionSelector,folder/'selector.pt')
            before=[state(m) for m in [anchor,raw,sel]]
            t=load_npz(folder/'transforms.npz');k=json.loads((folder/'safe_scale.json').read_text(encoding='utf-8-sig'))['kappa']
            scores=np.concatenate((f-f.mean(1,keepdims=True),o-o.mean(1,keepdims=True),g),1).astype(np.float64)
            cls=np.concatenate((z['CFP_CLS'],z['OCT_mean_CLS'] if b else z['OCT_first_CLS']),1).astype(np.float64)
            zs=(scores@t['score_projection']-t['score_mean'])/t['score_scale'];zh=(cls@t['CLS_projection']-t['CLS_mean'])/t['CLS_scale']
            context=((zs+zh-t['augmented_mean'])/t['augmented_scale']).astype(np.float32)
            ff,oo,gg=map(tt,(f,o,g));delta=torch.empty(n,1)
            for ix in partitions:delta[ix]=anchor(ff[ix],oo[ix],gg[ix])['delta']
            ga=apply_route_residual(gg,delta*np.float32(k));za=(torch.stack((ff,oo),1)*ga[:,:,None]).sum(1)
            gp=torch.empty(n,2);zp=torch.empty(n,4);rd=torch.empty(n,1)
            for ix in partitions:
                q=raw(tt(context[ix]),ff[ix],oo[ix],ga[ix]);gp[ix]=q['route'];zp[ix]=q['logits'];rd[ix]=q['delta']
            x=normalize(raw_view(za.numpy(),zp.numpy(),ga.numpy(),gp.numpy()),t['selector_mean'],t['selector_scale']);score=torch.empty(n)
            for ix in partitions:score[ix]=sel(tt(x[ix]))
            final,adopt=sel.choose(score,za,zp);outputs[arm]=final.numpy()
            details[arm]=dict(anchor_delta=delta.numpy(),anchor_route=ga.numpy(),anchor_logits=za.numpy(),candidate_delta=rd.numpy(),candidate_route=gp.numpy(),candidate_logits=zp.numpy(),selector_score=score.numpy(),adopt=adopt.numpy())
            assert before==[state(m) for m in [anchor,raw,sel]]
            assert all(not m.training and all(not p.requires_grad and p.grad is None for p in m.parameters()) for m in [anchor,raw,sel])
    assert len(outputs)==8 and all(v.shape==(n,4) and np.isfinite(v).all() for v in outputs.values())
    return outputs,details
