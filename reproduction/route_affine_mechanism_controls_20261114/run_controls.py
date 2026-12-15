"""One fixed CPU affine CE control; all other arms reuse historical endpoints."""
from pathlib import Path
import json,csv,hashlib,time,traceback,datetime
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from affine_readout import AffineRouteCorrection,safe_scale,replay
from single_label_metrics import evaluate
P=Path(__file__).resolve().parent;READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def statehash(m):return {n:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in m.hidden.state_dict().items()}
def data(cache,idx):
    with np.load(mark(cache),allow_pickle=False) as z:
        assert z['steps'][0]==0
        return z['ids'][idx].copy(),z['labels'][idx].copy(),[torch.from_numpy(z[n][0,idx].copy()) for n in ['CFP','corrected','route','prediction']]
def main():
    started=time.monotonic();torch.set_num_threads(4);c=read(P/'protocol.json')
    for p,h in c['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    for p,h in c['scripts_SHA256'].items():assert sha(P/p)==h,p
    for n in ['route_residual.py','single_label_metrics.py','interval_helpers.py']:
        assert sha(P/n)==sha(Path(c['historical_closeout'])/n)
    s=c['sources'];split=read(Path(s['split']));ids,y,cc=data(Path(s['cache']),np.asarray(split['fit_indices']));f,o,g,base=cc
    assert ids.tolist()==split['fit_ids'];yy=torch.from_numpy(y)
    with mark(Path(s['action_labels'])).open(encoding='utf-8-sig') as q:actions=list(csv.DictReader(q))
    assert [r['record_id'] for r in actions]==ids.tolist()
    act=np.asarray([r['action_label'] for r in actions]);ci=np.where(np.isin(act,['INCREASE_CFP','INCREASE_OCT']))[0]
    keep=base.argmax(1).numpy()==y;assert keep.sum()==449 and len(ci)==28
    m=AffineRouteCorrection().float().eval();frozen=statehash(m);initial={n:v.clone() for n,v in m.state_dict().items()}
    common=AffineRouteCorrection().float().eval();ck=torch.load(mark(Path(c['historical_affine_checkpoint'])),map_location='cpu',weights_only=True);common.load_state_dict(ck['state_dict'])
    assert statehash(common)==frozen
    assert sum(v.numel() for v in m.parameters())==97 and sum(v.numel() for v in m.parameters() if v.requires_grad)==9
    with torch.inference_mode():assert torch.equal(m(f,o,g)['prediction'],base)
    assert all(v.grad is None for v in m.parameters())
    out=P/'run';out.mkdir(exist_ok=False);trace=(out/'steps.jsonl').open('x',encoding='utf-8');params=list(m.output.parameters());accepted=attempts=0;status='BUDGET_COMPLETE';calls=1
    try:
        for attempt in range(1,c['max_opportunities']+1):
            attempts=attempt;r=m(f,o,g);calls+=1;loss=F.cross_entropy(r['prediction'][ci],yy[ci]);assert torch.isfinite(loss)
            grad=torch.autograd.grad(loss,params);G=np.concatenate([v.detach().double().numpy().reshape(-1) for v in grad]);assert np.isfinite(G).all()
            assert all(v.grad is None for v in m.hidden.parameters())
            if np.linalg.norm(G)<=c['ordinary_gradient_tolerance']:
                status='ZERO_GRADIENT';trace.write(json.dumps(dict(attempt=attempt,stop=status))+'\n');break
            direction=-G/np.max(np.abs(G));dot=float(G@direction);assert dot<0
            old=float(loss.detach());theta=np.r_[m.output.weight.detach().numpy().reshape(-1),m.output.bias.detach().numpy()].astype(np.float64);bt=c['backtracking'];chosen=None;last=None
            for j in range(bt['max_trials']):
                alpha=bt['start']*bt['shrink']**j;proposal=theta+alpha*direction;pp=dict(m.named_parameters());pp['output.weight']=torch.from_numpy(proposal[:8].astype(np.float32)[None,:]);pp['output.bias']=torch.from_numpy(proposal[8:].astype(np.float32))
                with torch.inference_mode():candidate=functional_call(m,pp,(f,o,g),strict=True);calls+=1;cl=float(F.cross_entropy(candidate['prediction'][ci],yy[ci]))
                assert np.isfinite(cl);last=dict(loss=cl,alpha=alpha,trials=j+1)
                if cl<=old+bt['armijo']*alpha*dot:chosen=(proposal,last);break
            if chosen is None:
                status='BACKTRACK_LIMIT';trace.write(json.dumps(dict(attempt=attempt,stop=status,last=last))+'\n');break
            proposal,details=chosen
            with torch.no_grad():m.output.weight.copy_(torch.from_numpy(proposal[:8].astype(np.float32)[None,:]));m.output.bias.copy_(torch.from_numpy(proposal[8:].astype(np.float32)))
            accepted+=1;assert statehash(m)==frozen
            trace.write(json.dumps(dict(attempt=attempt,accepted_update=accepted,loss_before=old,loss_after=details['loss'],alpha=details['alpha'],trials=details['trials']))+'\n');trace.flush()
        trace.flush();raw=replay(m,f,o,g,1.);k,upper,closed=safe_scale(f.numpy(),o.numpy(),g.numpy(),y,base.numpy(),raw['delta'])
        sa=replay(m,f,o,g,k);assert not (keep&(sa['logits'].argmax(1)!=y)).any()
        assert statehash(m)==frozen and all(v.grad is None for v in m.parameters())
        assert any(not torch.equal(v,initial[n]) for n,v in m.state_dict().items() if n.startswith('output.'))
        elapsed_fit=time.monotonic()-started
        cp=out/'ordinary_affine_terminal_raw.pt';torch.save(dict(state_dict=m.state_dict(),accepted_updates=accepted,attempts=attempts,stop=status,calibration_kappa=k,protocol_SHA256=sha(P/'protocol.json')),cp)
        save(out/'ordinary_fit_only_calibration.json',dict(kappa=k,safe_upper=upper,upper_closed=closed,fit449_new_errors=0,internal_used=False))
        # All fitting and scalar selection has ended before loading internal evaluation.
        overview=[];classes=[];sample=[];metrics={};stats={};commonk=ck['calibration_kappa'];casepred={}
        for subset,ikey,idkey in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
            xids,labels,cc=data(Path(s['cache']),np.asarray(split[ikey]));ff,oo,gg,bb=cc;assert xids.tolist()==split[idkey]
            vals={'BASELINE':dict(logits=bb.numpy(),delta=np.zeros((len(labels),1),dtype=np.float32),route=gg.numpy()),'ORDINARY_RAW':replay(m,ff,oo,gg,1.),'ORDINARY_SAFE':replay(m,ff,oo,gg,k),'COMMON_RAW':replay(common,ff,oo,gg,1.),'COMMON_SAFE':replay(common,ff,oo,gg,commonk)}
            constpath=Path(s['constant_control'])/f'{subset}_comparison_NOT_WEIGHTS.npz'
            with np.load(mark(constpath),allow_pickle=False) as z:
                assert np.array_equal(xids,z['record_ids']) and np.array_equal(labels,z['labels']);vals['GLOBAL_CONSTANT_REFERENCE']=dict(logits=z['GLOBAL_CONSTANT_SAFE_logits'].copy())
            oldpred=Path(c['historical_closeout'])/'completion'/f'{subset}_terminal_predictions.npz'
            with np.load(mark(oldpred),allow_pickle=False) as z:
                assert np.array_equal(vals['BASELINE']['logits'],z['BASELINE_logits'])
                assert np.array_equal(vals['COMMON_SAFE']['logits'],z['AFFINE_CONTROL_SEED0_logits'])
            metrics[subset]={};stats[subset]={};old=bb.argmax(1).numpy();good=old==labels;casepred[subset]={}
            for name in c['arms']:
                v=vals[name];z=v['logits'];pred=z.argmax(1);casepred[subset][name]=pred.copy();mt=evaluate(z,labels)['metrics']['softmax'];metrics[subset][name]=mt
                st=dict(correct_count=int((pred==labels).sum()),corrections=int(((~good)&(pred==labels)).sum()),new_errors=int((good&(pred!=labels)).sum()),dry_to_wet=int(((labels==1)&(pred==3)).sum()),pcv_to_wet=int(((labels==2)&(pred==3)).sum()));stats[subset][name]=st
                overview.append(dict(subset=subset,model=name,**{kk:mt[kk] for kk in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st))
                for j,cn in enumerate(['no_amd','dry_amd','pcv','wet_amd']):classes.append(dict(subset=subset,model=name,class_name=cn,support=mt['class_support'][j],Precision=mt['class_precision'][j],Recall=mt['recall'][j],F1=mt['class_F1'][j],AP=mt['class_AP'][j],AUC=mt['class_AUC'][j]))
                for j,rid in enumerate(xids):sample.append(dict(subset=subset,model=name,record_id=str(rid),label=int(labels[j]),baseline_prediction=int(old[j]),prediction=int(pred[j]),corrected=bool(not good[j] and pred[j]==labels[j]),new_error=bool(good[j] and pred[j]!=labels[j]),**{f'logit_{a}':float(z[j,a]) for a in range(4)},delta=float(v['delta'][j,0]) if 'delta' in v else 'NOT_AVAILABLE',route_CFP=float(v['route'][j,0]) if 'route' in v else 'NOT_AVAILABLE',route_OCT=float(v['route'][j,1]) if 'route' in v else 'NOT_AVAILABLE'))
            with (out/f'{subset}_predictions.npz').open('xb') as q:np.savez_compressed(q,record_ids=xids,labels=labels,**{name+'_'+kk:vv for name,v in vals.items() for kk,vv in v.items()})
        def dominance(a,b):
            am=metrics['internal122'][a];bm=metrics['internal122'][b];ss=stats['internal122'];d=[ss[a]['correct_count']-ss[b]['correct_count'],ss[b]['new_errors']-ss[a]['new_errors']]+[am[t]-bm[t] for t in ['mAP','mAUC','mS2','F1']]+[u-v for u,v in zip(am['recall'],bm['recall'])]
            return 'A_DOMINATES' if all(v>=0 for v in d) and any(v>0 for v in d) else 'B_DOMINATES' if all(v<=0 for v in d) and any(v<0 for v in d) else 'EQUAL' if all(v==0 for v in d) else 'MIXED'
        comparisons=[]
        for item in c['mechanism_contrasts']:
            for a,b in item['pairs']:
                for sub in ['fit488','internal122']:
                    sa,sb=stats[sub][a],stats[sub][b];ma,mb=metrics[sub][a],metrics[sub][b]
                    comparisons.append(dict(question=item['question'],subset=sub,A=a,B=b,correct_count_delta=sa['correct_count']-sb['correct_count'],corrections_delta=sa['corrections']-sb['corrections'],new_errors_delta=sa['new_errors']-sb['new_errors'],mAP_delta=ma['mAP']-mb['mAP'],mAUC_delta=ma['mAUC']-mb['mAUC'],F1_delta=ma['F1']-mb['F1'],prediction_changes=int((casepred[sub][a]!=casepred[sub][b]).sum()),internal_dominance=dominance(a,b) if sub=='internal122' else 'NOT_APPLICABLE'))
        gates={};b=metrics['internal122']['BASELINE'];co=metrics['internal122']['GLOBAL_CONSTANT_REFERENCE'];ct=stats['internal122']['GLOBAL_CONSTANT_REFERENCE']
        for n in ['ORDINARY_SAFE','COMMON_SAFE']:
            mt=metrics['internal122'][n];st=stats['internal122'][n];fs=stats['fit488'][n]
            gates[n]=dict(base_candidate=fs['corrections']>=2 and fs['new_errors']==0 and st['corrections']>=1 and st['new_errors']==0 and all(mt[t]>=b[t] for t in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(mt['recall'],b['recall'])),above_constant=st['correct_count']>=ct['correct_count'] and st['new_errors']<=ct['new_errors'] and mt['F1']>co['F1'] and mt['mAP']>=co['mAP'])
        tab(out/'comparison_metrics.csv',overview);tab(out/'per_class_metrics.csv',classes);tab(out/'per_sample_changes.csv',sample);tab(out/'mechanism_contrasts.csv',comparisons);save(out/'metrics_full.json',metrics);save(out/'gates.json',gates)
        assert all(sha(Path(p))==h for p,h in READS.items())
        save(out/'completed.json',dict(state='COMPLETE_ONE_MISSING_AFFINE_CONTROL',accepted_updates=accepted,attempts=attempts,stop=status,forward_calls=calls,elapsed_including_preflight_seconds=elapsed_fit,total_elapsed_seconds=time.monotonic()-started,calibration_kappa=k,frozen_hidden=True,checkpoint_SHA256=sha(cp),source_SHA256=READS,protocol_SHA256=sha(P/'protocol.json'),new_fits=1,ordinary_control_not_promoted=True,nonlinear_prior_NO_GO_unchanged=True,EI_forward=False,GPU=False,DEV79=False,Test=False,no_next_experiment=True,completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
        print(json.dumps(dict(state='COMPLETE',accepted_updates=accepted,attempts=attempts,stop=status,kappa=k,gates=gates,internal=[r for r in overview if r['subset']=='internal122'],contrasts=[r for r in comparisons if r['subset']=='internal122']),ensure_ascii=False,indent=2))
    except Exception as e:
        torch.save(dict(state_dict=m.state_dict(),accepted_updates=accepted,attempts=attempts,diagnostic_only=True),out/'failed_state_DIAGNOSTIC_ONLY.pt');save(out/'failed.json',dict(error=repr(e),traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:trace.close()
if __name__=='__main__':main()
