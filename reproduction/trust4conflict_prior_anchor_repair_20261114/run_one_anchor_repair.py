"""Saved-output diagnosis plus one precommitted CPU reliability-head repair."""
from pathlib import Path
import json,csv,hashlib,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from ei_bilinear_referral import EIBilinearReferral
P=Path(__file__).resolve().parent;R=P.parent;OLD=R/'trust4conflict_referral_learnability_control_20261114';READS={};UPDATES=0;START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
class AnchoredReferral(EIBilinearReferral):
    def forward(self,*args):
        raw=super().forward(*args);pm=raw['branch_probabilities'].max(2).values
        if not ((pm>0)&(pm<1)).all():raise ValueError('Prior not strictly interior')
        alpha=raw['referral_alpha'];delta=torch.log(alpha[:,:,1])-torch.log(alpha[:,:,0]);e=torch.expm1(delta)
        den=1+pm*e
        if not torch.isfinite(den).all() or not (den>0).all():raise ValueError('Nonfinite anchored correction')
        q=pm+pm*(1-pm)*e/den
        if not torch.isfinite(q).all() or not ((q>0)&(q<1)).all():raise ValueError('Invalid anchored reliability')
        g=args[-1].detach().float();gf,go=g.unbind(1);af,ao=(q/pm).unbind(1);shift=gf*go*(af-ao)/(gf*af+go*ao)
        route=torch.stack((gf+shift,go-shift),1);scores=torch.stack((args[2].detach(),args[3].detach()),1).float()
        return dict(trust=q,prediction=(scores*route[:,:,None]).sum(1),route=route,prior=pm,raw_alpha=alpha)
def main():
    global UPDATES
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    protocol=read(P/'protocol.json');pins=read(P/'previous_study_SHA256.json');assert all(sha(Path(k))==v for k,v in pins.items());READS.update(pins)
    done=read(OLD/'completed.json');split=read(P/'split_locked.json');assert sha(P/'split_locked.json')==sha(OLD/'split_locked.json')
    with np.load(mark(OLD/'predictions_TRAIN_SOURCE_ONLY.npz'),allow_pickle=False) as a:z={k:a[k].copy() for k in a.files}
    cf_path=Path(next(k for k in done['source_SHA256'] if k.endswith('paired_train_CLS.npz')));assert sha(cf_path)==done['source_SHA256'][str(cf_path)]
    with np.load(mark(cf_path),allow_pickle=False) as a:cf={k:a[k].copy() for k in ['ids','labels','cfp','oct_mean']}
    assert all(np.array_equal(z[k],cf[k]) for k in ['ids','labels'])
    fit=z['fit_indices'];hold=z['holdout_indices'];assert fit.tolist()==split['fit_indices'] and hold.tolist()==split['holdout_indices']
    t=z['target_correctness'].astype(bool);pm=z['MAX_SOFTMAX'];rf=z['BILINEAR'];changed=[];pairrows=[]
    for i in hold:
        bp=0 if pm[i,0]>pm[i,1] else 1;rp=0 if rf[i,0]>rf[i,1] else 1
        if t[i,0]!=t[i,1] and bp!=rp:changed.append(dict(record_id=str(z['ids'][i]),true_class=int(z['labels'][i]),old_selected=bp,new_selected=rp,result='gain' if t[i,rp] else 'loss',CFP_prediction=int(z['branch_scores'][i,0].argmax()),OCT_prediction=int(z['branch_scores'][i,1].argmax()),CFP_pmax=float(pm[i,0]),OCT_pmax=float(pm[i,1]),CFP_referral=float(rf[i,0]),OCT_referral=float(rf[i,1])))
    for j,bn in enumerate(['CFP','OCT_ROBUST']):
        pos=hold[t[hold,j]];neg=hold[~t[hold,j]];a=pm[pos,j,None]-pm[neg,j][None,:];b=rf[pos,j,None]-rf[neg,j][None,:]
        pairrows.append(dict(branch=bn,correct_records=len(pos),incorrect_records=len(neg),pair_count=len(pos)*len(neg),ordered_to_inverted=int(((a>0)&(b<0)).sum()),inverted_to_ordered=int(((a<0)&(b>0)).sum()),prior_AUROC=float(roc_auc_score(t[hold,j],pm[hold,j])),referral_AUROC=float(roc_auc_score(t[hold,j],rf[hold,j]))))
    table('prior_referral_changed_cases.csv',changed);table('within_branch_ranking_diagnosis.csv',pairrows)
    diagpath=Path(next(k for k in done['source_SHA256'] if k.endswith('train_endpoint_diagnostics.npz')));assert sha(diagpath)==done['source_SHA256'][str(diagpath)]
    with np.load(mark(diagpath),allow_pickle=False) as a:g=torch.from_numpy(a['route'][0].copy());baseline=torch.from_numpy(a['prediction'][0].copy());assert np.array_equal(a['ids'],z['ids'])
    scores=torch.from_numpy(z['branch_scores'].copy());target=torch.from_numpy(z['target_correctness'].copy());features=(torch.from_numpy(cf['cfp'].copy()),torch.from_numpy(cf['oct_mean'].copy()),scores[:,0],scores[:,1],g)
    m=AnchoredReferral().float();assert sum(p.numel() for p in m.parameters())==12292
    def forward(ix):return m(*(x[ix] for x in features))
    with torch.no_grad():initial=forward(np.arange(610))
    assert torch.equal(initial['trust'],torch.from_numpy(pm)) and torch.equal(initial['prediction'],baseline) and torch.equal(initial['route'],g)
    initial_hash={n:sha_bytes(v.detach().numpy()) for n,v in m.state_dict().items()}
    opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=0.,betas=(.9,.999),eps=1e-8)
    for step in range(1,201):
        opt.zero_grad(set_to_none=True);loss=F.mse_loss(forward(fit)['trust'],target[fit]);assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        opt.step();UPDATES=step;assert all(torch.isfinite(p).all() for p in m.parameters())
        with (P/'training_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(step=step,fit_MSE=float(loss.detach())))+'\n')
    opt.zero_grad(set_to_none=True);m.eval()
    with torch.no_grad():pred=forward(np.arange(610))['trust'].numpy().copy()
    methods={'MAX_SOFTMAX':pm,'STANDALONE_REFERRAL':rf,'ANCHORED_REFERRAL':pred};metrics=[];selection=[];details=[]
    for sn,ix in [('fit488',fit),('internal_development122',hold)]:
        single=ix[t[ix,0]!=t[ix,1]];bp=(pm[single,0]<=pm[single,1]).astype(int);bok=t[single,bp]
        for name,pr in methods.items():
            for j,bn in enumerate(['CFP','OCT_ROBUST']):metrics.append(dict(split=sn,method=name,branch=bn,Brier=float(np.mean((pr[ix,j].astype(float)-t[ix,j])**2)),AUROC=float(roc_auc_score(t[ix,j],pr[ix,j]))))
            pick=(pr[single,0]<=pr[single,1]).astype(int);ok=t[single,pick]
            selection.append(dict(split=sn,method=name,N=len(single),selected_correct=int(ok.sum()),gained_vs_prior=int((ok&~bok).sum()),lost_vs_prior=int((~ok&bok).sum()),net_vs_prior=int(ok.sum()-bok.sum())))
        for i in ix:
            row=dict(split=sn,record_id=str(z['ids'][i]),true_class=int(z['labels'][i]),CFP_correct=bool(t[i,0]),OCT_correct=bool(t[i,1]))
            for name,pr in methods.items():row[name+'_CFP']=float(pr[i,0]);row[name+'_OCT']=float(pr[i,1]);row[name+'_selected_correct']=bool(t[i,0 if pr[i,0]>pr[i,1] else 1])
            details.append(row)
    metric=lambda name:[a for a in metrics if a['split']=='internal_development122' and a['method']==name]
    sel={a['method']:a for a in selection if a['split']=='internal_development122'}
    accepted=all(a['Brier']<b['Brier'] for a,b in zip(metric('ANCHORED_REFERRAL'),metric('MAX_SOFTMAX'))) and sel['ANCHORED_REFERRAL']['selected_correct']>sel['MAX_SOFTMAX']['selected_correct']
    table('reliability_metrics.csv',metrics);table('selection_tradeoffs.csv',selection);table('per_record_selection.csv',details)
    ck=P/'anchored_endpoint0200.pt'
    with ck.open('xb') as f:torch.save(dict(state_dict=m.state_dict(),updates=200,parameters=12292,protocol_SHA256=sha(P/'protocol.json')),f)
    with (P/'predictions_TRAIN_SOURCE_ONLY.npz').open('xb') as f:np.savez_compressed(f,ids=z['ids'],labels=z['labels'],fit_indices=fit,holdout_indices=hold,branch_probabilities=z['branch_probabilities'],targets=z['target_correctness'],anchored_reliability=pred)
    assert all(sha(Path(k))==v for k,v in READS.items()) and all(p.grad is None for p in m.parameters()) and not torch.cuda.is_initialized()
    save('completed.json',dict(state='completed',updates=200,parameters=12292,accepted=accepted,holdout_selection=sel,holdout_metrics=metric('ANCHORED_REFERRAL'),initial_identity_exact=True,initial_state_SHA256=initial_hash,checkpoint_SHA256=sha(ck),source_SHA256=READS,original_network_forward=0,original_updates=0,fusion_loss_training=False,DEV79=False,Test=False,CPU_only=True,elapsed_seconds=time.monotonic()-START,stop=True))
    print(json.dumps(dict(accepted=accepted,selection=sel,metrics=metric('ANCHORED_REFERRAL')),indent=2))
def sha_bytes(a):return hashlib.sha256(a.tobytes()).hexdigest()
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),completed_updates=UPDATES,auto_retry=False));raise
