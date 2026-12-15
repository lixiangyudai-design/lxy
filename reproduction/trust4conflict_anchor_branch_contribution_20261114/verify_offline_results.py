"""Independent normalized-form route algebra and sklearn metrics, no models."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support
P=Path(__file__).resolve().parent;R=P.parent
r=json.loads((P/'execution_receipt.json').read_text());a=R/'trust4conflict_prior_anchor_repair_20261114';o=R/'trust4conflict_referral_learnability_control_20261114'
with np.load(o/'predictions_TRAIN_SOURCE_ONLY.npz',allow_pickle=False) as z:scores=z['branch_scores'].astype(float);pm=z['MAX_SOFTMAX'].astype(float);y=z['labels'];fit=z['fit_indices'];hold=z['holdout_indices']
with np.load(a/'predictions_TRAIN_SOURCE_ONLY.npz',allow_pickle=False) as z:q=z['anchored_reliability'].astype(float)
source=next(p for p in r['inputs_SHA256'] if p.endswith('train_endpoint_diagnostics.npz'))
with np.load(source,allow_pickle=False) as z:g=z['route'][0].astype(float)
conditions={'PRIOR_ONLY':pm,'CFP_ONLY_ANCHORED':np.stack([q[:,0],pm[:,1]],1),'OCT_ONLY_ANCHORED':np.stack([pm[:,0],q[:,1]],1),'BOTH_ANCHORED':q}
expected=list(csv.DictReader((P/'multiclass_fusion_metrics.csv').open(encoding='utf-8-sig')));checks=[]
with np.load(P/'four_condition_logits_TRAIN_SOURCE_ONLY.npz',allow_pickle=False) as saved:
    for name,reliability in conditions.items():
        factors=reliability/pm;route=g.sum(1,keepdims=True)*g*factors/(g*factors).sum(1,keepdims=True);logits=(scores*route[:,:,None]).sum(1)
        assert np.array_equal(logits.argmax(1),saved[name].argmax(1))
        checks.append(dict(condition=name,normalization_formula_vs_difference_formula_max_logit_difference=float(np.max(abs(logits-saved[name]))),all610_predictions_equal=True))
        for split,ix in [('fit488',fit),('internal_development122',hold)]:
            row=next(x for x in expected if x['split']==split and x['condition']==name)
            probs=softmax(saved[name][ix].astype(float),axis=1)
            ap=np.mean([average_precision_score(y[ix]==c,probs[:,c]) for c in range(4)]);auc=np.mean([roc_auc_score(y[ix]==c,probs[:,c]) for c in range(4)])
            p,rec,f1,_=precision_recall_fscore_support(y[ix],logits[ix].argmax(1),average='macro',zero_division=0)
            assert abs(ap-float(row['mAP']))<1e-12 and abs(auc-float(row['mAUC']))<1e-12 and abs(f1-float(row['MacroF1']))<1e-12
            assert int((logits[ix].argmax(1)==y[ix]).sum())==int(row['correct'])
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in r['inputs_SHA256'].items())
with (P/'independent_verification.json').open('x',encoding='utf-8') as f:json.dump(dict(state='PASS_OFFLINE_RECOMPUTATION',checks=checks,all_metrics_checked=True,saved_inputs_unchanged=True,parameter_updates=0,model_forward_calls=0),f,indent=2)
print('PASS independent original-route algebra and fixed-condition metric verification')
