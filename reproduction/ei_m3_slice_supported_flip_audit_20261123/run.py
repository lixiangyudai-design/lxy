"""Retrospective replay of one fixed, label-free OCT slice confirmation rule."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
LOCAL=HERE.parent
PATCH=LOCAL/'ei_m3_spatial_evidence_matched_20261123'
HOLD=LOCAL/'ei_m3_flip_only_holdout122_20261123'
sys.path.insert(0,str(PATCH))
import fit as fx


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def apply(base,proposed,instances,offsets):
    assert base.shape==proposed.shape
    assert len(offsets)==len(base)+1 and offsets[0]==0 and offsets[-1]==len(instances)
    assert (np.diff(offsets)>0).all()
    old,new=base.argmax(1),proposed.argmax(1)
    flip=old!=new
    assert np.isin(old[flip],[2,3]).all() and np.isin(new[flip],[2,3]).all()
    # PCV is class 2 and wet AMD is class 3.
    supports=np.array([np.count_nonzero(instances[a:b,new[i]]>instances[a:b,old[i]]) if flip[i] else 0
                       for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:]))])
    paired_margin=instances[:,2]-instances[:,3]
    keep=flip & (supports>0)
    z=np.where(keep[:,None],proposed,base)
    assert np.array_equal(z[~keep],base[~keep])
    assert np.array_equal(z[keep],proposed[keep])
    return z,keep,supports,flip,paired_margin


def main():
    plan=fx.read(HERE/'protocol.json')
    assert 'at least one OCT slice' in plan['rule']
    h=fx.read(HOLD/'server_results/export_complete.json')
    r=fx.read(PATCH/'server_results/export_complete.json')
    m=fx.read(PATCH/'outcome.json')
    old122=HOLD/'holdout_outputs.npz'
    holdout_file_hashes={}
    for line in (HOLD/'completed_SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        digest,name=line.split('  ',1)
        holdout_file_hashes[name]=digest
    setups=[
        ('122',old122,holdout_file_hashes['holdout_outputs.npz'],'flip_only',
            HOLD/'server_results/development122_responses.npz',h['exports']['development122']['sha256']),
        ('97',PATCH/'calibration_outputs.npz',m['hashes']['calibration_outputs.npz'],'permuted_layout',
            PATCH/'server_results/calibration97_responses.npz',r['exports']['calibration97']['sha256']),
    ]
    all_rows,case_rows,class_rows=[],[],[]
    sources={}
    for split,pp,ph,s,sp,sh in setups:
        d=fx.arrays(pp,ph)
        bags=fx.arrays(sp,sh)
        sources[str(pp)]=ph
        sources[str(sp)]=sh
        assert all(np.array_equal(d[k],bags[k]) for k in ('ids','labels'))
        assert len(d['ids'])==len(set(d['ids']))==int(split)
        assert np.array_equal(np.diff(bags['offsets']),bags['counts'])
        p0=d['baseline']
        p1=d[s]
        if split=='97':
            p1=np.where((p0.argmax(1)!=p1.argmax(1))[:,None],p1,p0)
        p2,keep,supports,flip,margins=apply(p0,p1,bags['slice_scores'],bags['offsets'])
        assert np.array_equal(p1[~flip],p0[~flip])
        y=d['labels']
        bpred=p0.argmax(1)
        for arm,logits in [('baseline',p0),('flip_only',p1),('confirmed_flip',p2)]:
            e=fx.evaluate(logits,y)['metrics']['softmax']
            good=logits.argmax(1)==y
            rep=(bpred!=y)&good
            harm=(bpred==y)&~good
            all_rows.append(dict(split=split,condition=arm,correct=int(good.sum()),N=len(y),repaired=int(rep.sum()),
                                 harmed=int(harm.sum()),**{k:e[k] for k in ('mAP','mAUC','mS2','Precision','Recall','F1','accuracy')}))
            for j,klass in enumerate(fx.CLASS_NAMES):
                mask=y==j
                class_rows.append(dict(split=split,condition=arm,class_name=klass,N=int(mask.sum()),correct=int((mask&good).sum()),
                     repaired=int((mask&rep).sum()),harmed=int((mask&harm).sum()),AP=e['class_AP'][j],
                     AUC=e['class_AUC'][j],Recall=e['recall'][j],F1=e['class_F1'][j]))
        for i in np.flatnonzero(flip):
            a,b=bags['offsets'][i:i+2]
            after=p1[i].argmax()
            case_rows.append(dict(split=split,record_id=d['ids'][i],true_class=fx.CLASS_NAMES[y[i]],
               baseline_prediction=fx.CLASS_NAMES[bpred[i]],candidate_prediction=fx.CLASS_NAMES[after],
               original_flip_correct=bool(after==y[i]),confirmed=bool(keep[i]),slice_count=int(b-a),
               slices_supporting=int(supports[i]),slice_PCV_minus_wet=json.dumps(margins[a:b].astype(float).tolist()),
               original_fused_PCV_minus_wet=float(p0[i,2]-p0[i,3]),
               proposed_fused_PCV_minus_wet=float(p1[i,2]-p1[i,3])))
    fx.csvdump(HERE/'metrics.csv',all_rows)
    fx.csvdump(HERE/'per_class.csv',class_rows)
    fx.csvdump(HERE/'flip_cases.csv',case_rows)
    fx.write(HERE/'audit.json',dict(results=all_rows,inputs_SHA256=sources,protocol_SHA256=sha(HERE/'protocol.json'),
                                     retrospective=True,fit=False,model_forward=False,formal_Test_accessed=False))
    for row in all_rows:print(row)


if __name__=='__main__':
    main()

