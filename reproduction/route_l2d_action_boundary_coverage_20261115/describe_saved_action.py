"""Parameter-free action descriptors. No labels, fitted statistics or prediction rule."""
import numpy as np

CLASS_ORDER=['no_amd','dry_amd','pcv','wet_amd']

def probability(z):
    z=np.asarray(z,dtype=np.float64)
    p=np.exp(z-z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)

def describe(anchor_logits,candidate_logits,CFP_scores,OCT_scores,anchor_route,candidate_route):
    inputs=[np.asarray(v) for v in [anchor_logits,candidate_logits,CFP_scores,OCT_scores,anchor_route,candidate_route]]
    a,b,f,o,g0,g1=inputs;n=len(a)
    assert n>0 and all(v.shape==(n,4) for v in inputs[:4])
    assert all(v.shape==(n,2) for v in inputs[4:])
    assert all(np.isfinite(v).all() for v in inputs)
    a,b,f,o,g0,g1=[v.astype(np.float64) for v in inputs]
    ca=a.argmax(1);cb=b.argmax(1);i=np.arange(n)
    pa,pb=probability(a),probability(b)
    # The axis uses predicted classes only, never the disease label.
    am=a[i,ca]-a[i,cb];bm=b[i,ca]-b[i,cb]
    fm=f[i,ca]-f[i,cb];om=o[i,ca]-o[i,cb]
    dg=g1-g0
    out={
        'from_class':ca,'to_class':cb,'decision_disagreement':ca!=cb,
        'anchor_CFP_weight':g0[:,0],'candidate_CFP_weight':g1[:,0],
        'CFP_weight_change':dg[:,0],'OCT_weight_change':dg[:,1],
        'anchor_pair_margin':am,'candidate_pair_margin':bm,'pair_margin_change':bm-am,
        'CFP_pair_margin':fm,'OCT_pair_margin':om,'branch_pair_margin_difference':fm-om,
        'branch_pair_sign_conflict':fm*om<0,
        'route_predicted_pair_margin_change':dg[:,0]*fm+dg[:,1]*om,
        'route_pair_margin_rounding_residual':(bm-am)-(dg[:,0]*fm+dg[:,1]*om),
        'anchor_pair_probability_margin':pa[i,ca]-pa[i,cb],
        'candidate_pair_probability_margin':pb[i,ca]-pb[i,cb],
        'anchor_top1_top2_probability_gap':np.sort(pa,axis=1)[:,-1]-np.sort(pa,axis=1)[:,-2],
        'candidate_top1_top2_probability_gap':np.sort(pb,axis=1)[:,-1]-np.sort(pb,axis=1)[:,-2],
        'maximum_class_probability_change':np.abs(pb-pa).max(1),
        'probability_L1_change':np.abs(pb-pa).sum(1),
    }
    assert all(v.shape==(n,) and np.isfinite(v).all() for v in out.values())
    assert (am>=0).all() and (bm<=0).all()
    return out
