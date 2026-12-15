from pathlib import Path
import json,hashlib,csv
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parent;d=json.loads((P/'completed.json').read_text());cp=P/'anchored_endpoint0200.pt'
assert hashlib.sha256(cp.read_bytes()).hexdigest()==d['checkpoint_SHA256']
state=torch.load(cp,map_location='cpu',weights_only=True)['state_dict'];s={k:v.numpy().astype(float) for k,v in state.items()}
cf_path=next(k for k in d['source_SHA256'] if k.endswith('paired_train_CLS.npz'))
with np.load(cf_path,allow_pickle=False) as cf:hs=[cf['cfp'].astype(float),cf['oct_mean'].astype(float)]
z=np.load(P/'predictions_TRAIN_SOURCE_ONLY.npz',allow_pickle=False);probs=z['branch_probabilities'].astype(float);pm=probs.max(2);truth=z['targets'];out=[]
for j,b in enumerate(['cfp','oct']):
    logits=np.einsum('nh,thc,nc->nt',hs[j],s[b+'.weight'],probs[:,j])+s[b+'.bias'];a=np.logaddexp(0,logits)+1;delta=np.log(a[:,1])-np.log(a[:,0]);e=np.expm1(delta);q=pm[:,j]+pm[:,j]*(1-pm[:,j])*e/(1+pm[:,j]*e);out.append(q)
pred=np.stack(out,1);error=float(np.max(abs(pred-z['anchored_reliability'])));assert error<2e-6
assert np.array_equal(pred[:,0]>pred[:,1],z['anchored_reliability'][:,0]>z['anchored_reliability'][:,1])
hold=z['holdout_indices'];single=hold[truth[hold,0]!=truth[hold,1]];pick=(pred[single,0]<=pred[single,1]).astype(int);bp=(pm[single,0]<=pm[single,1]).astype(int);good=truth[single,pick].astype(bool);base=truth[single,bp].astype(bool)
assert (int(good.sum()),int((good&~base).sum()),int((~good&base).sum()))==(19,4,3)
for j in range(2):
    row=d['holdout_metrics'][j];assert abs(np.mean((pred[hold,j]-truth[hold,j])**2)-row['Brier'])<2e-6;assert abs(roc_auc_score(truth[hold,j],pred[hold,j])-row['AUROC'])<1e-12
assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==h for k,h in d['source_SHA256'].items())
assert len((P/'training_log.jsonl').read_text().splitlines())==200
with (P/'independent_verification.json').open('x',encoding='utf-8') as f:json.dump(dict(state='PASS',max_trust_abs_difference=error,all610_selection_decisions_equal=True,holdout_correct=19,gained_vs_prior=4,lost_vs_prior=3,Brier_and_AUROC_match=True,source_hashes_unchanged=True,updates_verified=200,new_updates_in_verification=0),f,indent=2)
print('Independent verification PASS; trust max difference',error)
