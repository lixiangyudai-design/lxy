"""Independent endpoint arithmetic; no model objects or parameter updates."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
import torch
from scipy.special import erf
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parent
done=json.loads((P/'completed.json').read_text(encoding='utf-8'))
assert done['updates']=={'BILINEAR':200,'CONCAT_MLP':200} and done['head_fit_runs']==2
z=np.load(P/'predictions_TRAIN_SOURCE_ONLY.npz',allow_pickle=False)
source=Path(next(p for p in done['source_SHA256'] if p.endswith('paired_train_CLS.npz')))
with np.load(source,allow_pickle=False) as c:
    assert np.array_equal(c['ids'],z['ids']) and np.array_equal(c['labels'],z['labels'])
    features=[c['cfp'].astype(float),c['oct_mean'].astype(float)]
prob=z['branch_probabilities'].astype(float);target=z['target_correctness'].astype(float)
assert np.array_equal(target,z['branch_scores'].argmax(2)==z['labels'][:,None])
checks=[];predictions={'MAX_SOFTMAX':z['MAX_SOFTMAX']}
for name in ['BILINEAR','CONCAT_MLP']:
    cp=P/done['checkpoints'][name]['file'];assert hashlib.sha256(cp.read_bytes()).hexdigest()==done['checkpoints'][name]['SHA256']
    obj=torch.load(cp,map_location='cpu',weights_only=True);s={k:v.numpy().astype(float) for k,v in obj['state_dict'].items()};values=[]
    for j,branch in enumerate(['cfp','oct']):
        if name=='BILINEAR':raw=np.einsum('nh,thc,nc->nt',features[j],s[branch+'.weight'],prob[:,j])+s[branch+'.bias']
        else:
            x=np.concatenate([features[j],prob[:,j]],1);h=x@s[branch+'.hidden.weight'].T+s[branch+'.hidden.bias'];h=h*.5*(1+erf(h/np.sqrt(2)))
            raw=h@s[branch+'.output.weight'].T+s[branch+'.output.bias']
        alpha=np.logaddexp(0,raw)+1;values.append(alpha[:,1]/alpha.sum(1))
    pr=np.stack(values,1);error=float(np.max(abs(pr-z[name])));assert error<2e-6
    assert np.array_equal(pr[:,0]>pr[:,1],z[name][:,0]>z[name][:,1])
    predictions[name]=pr;checks.append(dict(arm=name,max_trust_abs_difference=error,all610_branch_choices_identical=True,updates=obj['updates']))
rows=list(csv.DictReader((P/'reliability_metrics.csv').open(encoding='utf-8-sig')))
for row in rows:
    ix=z['fit_indices'] if row['split']=='fit488' else z['holdout_indices'];j=['CFP','OCT_ROBUST'].index(row['branch']);brier=np.mean((predictions[row['method']][ix,j]-target[ix,j])**2)
    assert abs(brier-float(row['Brier']))<2e-6
    if row['correctness_AUROC']:assert abs(roc_auc_score(target[ix,j],predictions[row['method']][ix,j])-float(row['correctness_AUROC']))<1e-12
for row in csv.DictReader((P/'branch_selection_tradeoffs.csv').open(encoding='utf-8-sig')):
    ix=z['fit_indices'] if row['split']=='fit488' else z['holdout_indices'];ix=ix[target[ix,0]!=target[ix,1]];pr=predictions[row['method']];pick=(pr[ix,0]<=pr[ix,1]).astype(int);base=(predictions['MAX_SOFTMAX'][ix,0]<=predictions['MAX_SOFTMAX'][ix,1]).astype(int)
    ok=target[ix,pick].astype(bool);bk=target[ix,base].astype(bool)
    assert int(ok.sum())==int(row['selected_correct']) and int((ok&~bk).sum())==int(row['gained_vs_pmax']) and int((~ok&bk).sum())==int(row['lost_vs_pmax'])
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in done['source_SHA256'].items())
plan=json.loads((P/'continuation_plan.json').read_text());assert done['checkpoints']['BILINEAR']['SHA256']==plan['bilinear_checkpoint_SHA256']
with (P/'independent_verification.json').open('x',encoding='utf-8') as f:json.dump(dict(state='PASS_ENDPOINT_RECOMPUTATION',checks=checks,all_branch_choices_match=True,all_Brier_and_AUROC_match=True,all_selection_tradeoffs_match=True,completed_bilinear_checkpoint_not_retrained_or_modified=True,original_inputs_unchanged=True,parameter_updates=0),f,indent=2)
print(json.dumps(checks));print('PASS independent endpoint recomputation; no training')
