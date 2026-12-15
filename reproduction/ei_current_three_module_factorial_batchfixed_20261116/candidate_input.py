"""Fixed label-free 8D output-action representation; not a classifier."""
import numpy as np

CLASS_ORDER=['no_amd','dry_amd','pcv','wet_amd']
# Orthonormal contrasts of the full four-class simplex; no class discarded.
H=np.array([[1/np.sqrt(2),1/np.sqrt(6),1/np.sqrt(12)],
            [-1/np.sqrt(2),1/np.sqrt(6),1/np.sqrt(12)],
            [0.,-2/np.sqrt(6),1/np.sqrt(12)],
            [0.,0.,-3/np.sqrt(12)]],dtype=np.float64)

def probabilities(z):
    z=np.asarray(z,dtype=np.float64)
    assert z.ndim==2 and z.shape[1]==4 and np.isfinite(z).all()
    e=np.exp(z-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

def raw_view(anchor_logits,candidate_logits,anchor_route,candidate_route):
    p0=probabilities(anchor_logits);p1=probabilities(candidate_logits)
    g0=np.asarray(anchor_route,dtype=np.float64);g1=np.asarray(candidate_route,dtype=np.float64)
    assert p0.shape==p1.shape and g0.shape==g1.shape==(len(p0),2)
    assert np.isfinite(g0).all() and np.isfinite(g1).all()
    x=np.column_stack((p0@H,p1@H,g0[:,0],g1[:,0]))
    assert x.shape==(len(p0),8) and np.isfinite(x).all()
    return x

def fit_reference_scaling(current_raw,fit_indices):
    # Reference uses only current deployment-action rows of the original fit488.
    x=np.asarray(current_raw,dtype=np.float64)[fit_indices]
    return x.mean(0),np.maximum(x.std(0),1e-6)

def normalize(x,mean,scale):
    y=(np.asarray(x,dtype=np.float64)-mean)/scale
    assert np.isfinite(y).all()
    return y.astype(np.float32)
