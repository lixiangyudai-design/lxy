"""Validation-only, label-aware oracle feasibility; not a usable classifier."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'reproduction/mS2_audit_20261019'
OUT=AUDIT/'case_audit/gate_reachability.json'

def candidates(c,o,y):
    # All true-vs-other intersection points partition [0,1] into intervals
    # on which whether the true class wins is constant. Also check boundaries
    # using numpy argmax, so tie behavior matches the deployed decision.
    points={0.,1.}
    for j in range(4):
        if j==y:continue
        a=float(c[y]-c[j]);b=float((o[y]-o[j])-a)
        if b!=0:
            w=-a/b
            if 0<=w<=1:points.add(w)
    p=sorted(points)
    return p+[(a+b)/2 for a,b in zip(p[:-1],p[1:])]

def possible(c,o,y):
    ws=candidates(c,o,y)
    wins=[w for w in ws if int(((1-w)*c+w*o).argmax())==y]
    return (len(wins)>0), (wins[0] if wins else None)

def unit():
    # Both endpoints are wrong, but an intermediate convex mixture can be right.
    assert possible(np.array([2.,1.5,0,0]),np.array([0,1.5,2.,0]),1)[0]
    # A class below the same competitor in both branches cannot become top.
    assert not possible(np.array([2.,1.,0,0]),np.array([3.,1.,0,0]),1)[0]
    # Exact tie must obey first-index argmax.
    assert not possible(np.array([1.,1.,0,0]),np.array([1.,1.,0,0]),1)[0]
    assert possible(np.array([1.,1.,0,0]),np.array([1.,1.,0,0]),0)[0]

def main():
    assert not OUT.exists();unit();runs=[]
    for seed in range(3):
        path=AUDIT/f'baseline_cosine_nll_seed{seed}_val_raw.npz'
        with np.load(path) as a:
            c=a['cfp_second_logits'].astype(np.float64);o=a['oct_second_logits'].astype(np.float64)
            y=a['labels'];pred=a['fused_logits'].argmax(1);ids=a['ids']
            rows=[]
            for i in range(len(y)):
                can,w=possible(c[i],o[i],int(y[i]))
                rows.append(dict(id=str(ids[i]),y=int(y[i]),baseline_pred=int(pred[i]),wrong=bool(pred[i]!=y[i]),
                                 any_convex_gate_can_correct=can,oracle_oct_weight_example=w))
        wrong=[r for r in rows if r['wrong']]
        runs.append(dict(seed=seed,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            cases=len(rows),baseline_errors=len(wrong),
            wrong_gate_correctable=sum(r['any_convex_gate_can_correct'] for r in wrong),
            wrong_gate_uncorrectable=sum(not r['any_convex_gate_can_correct'] for r in wrong),
            independent_case_oracle_max_correct=sum(r['any_convex_gate_can_correct'] for r in rows),cases_detail=rows))
    result=dict(scope='Validation-only, frozen second-round branch logits, any sample-dependent scalar convex CFP/OCT gate; no training or new inference',
        interpretation='Label-aware feasibility upper bound on correct predictions for these frozen logits. Not an implementable gate, attainable learned performance, or an mS2 upper bound.',
        limitations=['Best checkpoints are fixed; branch logits can evolve in later training.',
                     'Does not test class-specific/non-convex fusion or new feature extractors.',
                     'Feasibility uses float64 interpolation of cached outputs, not exact BF16 kernels.',
                     'A correctable sample is not necessarily learnable from available features.'],unit_checks_passed=True,runs=runs)
    OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k!='cases_detail'} for r in runs],indent=2))

if __name__=='__main__':main()
