"""Read-only CPU decomposition of saved affine heads. No optimizer/backward."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,hashlib,time,traceback,importlib.util
import numpy as np,torch
from torch.nn import functional as F
H=Path(__file__).resolve().parent;R=H.parent;S=R/'ei_patch_channel_relation_control_20261110';READ={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 READ[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rs):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def prob(z):
 e=np.exp(z-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
def margin(z,y):
 wrong=z.copy();wrong[np.arange(len(y)),y]=-np.inf
 return z[np.arange(len(y)),y]-wrong.max(1)
def main():
 torch.set_num_threads(4)
 protocol=load(H/'protocol.json');pins=load(H/'analysis_source_pins.json')
 for n,w in pins.items():assert sha(Path(n))==w,n
 done=load(S/'completed_fit.json');assert done['state']=='completed'
 for n,w in done['inputs'].items():assert sha(Path(n))==w,n;READ[n]=w
 cp=S/'heads_step0050.pt';assert sha(cp)==done['checkpoint_SHA256'];READ[str(cp)]=sha(cp)
 state=torch.load(cp,map_location='cpu',weights_only=True)
 data=arr(S/'verified_download/train_relation_descriptors.npz');out=arr(S/'outputs_step0050.npz')
 glob=arr(R/'ei_oct_detail_information_control_20261109/verified_download/train_features.npz')
 oldprotocol=load(S/'protocol.json');oldmetrics=load(S/'full_metrics.json')
 for obj in [out,glob]:
  for k in ['ids','labels','baseline_logits']:assert np.array_equal(obj[k],data[k]),k
 fit=out['fit_indices'];hold=out['holdout_indices'];assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 ids=data['ids'];y=data['labels'];base=data['baseline_logits'].astype(np.float64);bp=base.argmax(1)
 assert len(set(ids))==610
 globalx=np.concatenate([glob['global_CFP'],glob['global_OCT']],1)
 source_metric=S/'single_label_metrics.py';READ[str(source_metric)]=sha(source_metric)
 spec=importlib.util.spec_from_file_location('metrics',source_metric);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 arms=oldprotocol['arms'];dec={};records=[];summary=[];metricrows=[];classrows=[];allmetrics={};components=dict(ids=ids,labels=y,fit_indices=fit,holdout_indices=hold,base=base)
 for a in arms:
  raw=np.concatenate([globalx,np.zeros((610,28),np.float32) if a=='GLOBAL' else data[a]],1).astype(np.float64)
  mu=raw[fit].mean(0);sd=raw[fit].std(0);sd=np.where(sd>=1e-8,sd,1.)
  assert np.array_equal(mu,state['normalization'][a]['mean'].numpy()) and np.array_equal(sd,state['normalization'][a]['std'].numpy())
  x=((raw-mu)/sd).astype(np.float32);st=state['states'][a]
  assert st['weight'].shape==(4,1564) and st['bias'].shape==(4,) and all(torch.isfinite(t).all() for t in st.values())
  with torch.inference_mode():
   native=(torch.from_numpy(data['baseline_logits'])+F.linear(torch.from_numpy(x),st['weight'],st['bias'])).numpy()
  assert np.array_equal(native,out[a]),a
  w=st['weight'].double().numpy();bias=st['bias'].double().numpy()
  g=x[:,:1536].astype(np.float64)@w[:,:1536].T+bias;l=x[:,1536:].astype(np.float64)@w[:,1536:].T
  full=native.astype(np.float64);roundoff=full-(base+g+l)
  # Error tolerance is measured from native reconstruction, not an efficacy threshold.
  bound=2*np.abs(roundoff).max(1)+1e-12
  local=base+l;globalonly=base+g;local_bias=local+bias
  pred=full.argmax(1);lp=local.argmax(1);gp=globalonly.argmax(1)
  bm=margin(base,y);fm=margin(full,y);lm=margin(local,y);gm=margin(globalonly,y)
  cf=full.copy();cf[np.arange(len(y)),y]=-np.inf;competitor=cf.argmax(1)
  dg=g[np.arange(len(y)),y]-g[np.arange(len(y)),competitor]
  dl=l[np.arange(len(y)),y]-l[np.arange(len(y)),competitor]
  canceled=(bp!=y)&(pred!=y)&(lm>bound)&(margin(local_bias,y)>bound)&(fm < -bound)&(dl>bound)&(dg < -bound)
  harmed=(bp==y)&(lp!=y);localfix=(bp!=y)&(lp==y)
  dec[a]=dict(g=g,l=l,full=full,local=local,globalonly=globalonly,roundoff=roundoff,bound=bound,canceled=canceled,lp=lp,pred=pred)
  for k,v in [('global_increment',g),('local_increment',l),('native_full',full),('base_plus_local',local),('base_plus_global',globalonly),('roundoff',roundoff)]:components[a+'_'+k]=v
  for tag,ix in [('fit488',fit),('internal122',hold)]:
   for mode,z in [('FROZEN_BASELINE',base),('FULL',full),('BASE_PLUS_GLOBAL',globalonly),('BASE_PLUS_LOCAL',local)]:
    m=mod.evaluate(z[ix],y[ix])['metrics']['softmax'];allmetrics[tag+'|'+a+'|'+mode]=m;pr=z[ix].argmax(1)
    if mode=='FULL':
     for k,v in m.items():assert np.allclose(np.asarray(v),np.asarray(oldmetrics[tag][a][k]),atol=1e-14,rtol=0),(tag,a,k)
    metricrows.append(dict(split=tag,arm=a,condition=mode,N=len(ix),correct=int((pr==y[ix]).sum()),**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixes=int(((pr==y[ix])&(bp[ix]!=y[ix])).sum()),new_errors=int(((pr!=y[ix])&(bp[ix]==y[ix])).sum())))
    for c,name in enumerate(mod.CLASS_NAMES):classrows.append(dict(split=tag,arm=a,condition=mode,class_name=name,N=m['class_support'][c],AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
   centeredg=g[ix]-g[ix].mean(1,keepdims=True);centeredl=l[ix]-l[ix].mean(1,keepdims=True)
   summary.append(dict(split=tag,arm=a,N=len(ix),local_fixes=int(localfix[ix].sum()),local_new_errors=int(harmed[ix].sum()),net_local_fixes=int(localfix[ix].sum()-harmed[ix].sum()),robust_canceled_fixes=int(canceled[ix].sum()),positive_local_negative_global_pair=int(((dl[ix]>bound[ix])&(dg[ix]<-bound[ix])).sum()),median_global_centered_L2=float(np.median(np.linalg.norm(centeredg,axis=1))),median_local_centered_L2=float(np.median(np.linalg.norm(centeredl,axis=1))),max_native_roundoff=float(abs(roundoff[ix]).max()),local_weight_L2=float(np.linalg.norm(w[:,1536:])),global_weight_L2=float(np.linalg.norm(w[:,:1536]))))
   for i in ix:
    r=dict(split=tag,arm=a,record_id=str(ids[i]),true_class=mod.CLASS_NAMES[y[i]],baseline_pred=mod.CLASS_NAMES[bp[i]],full_pred=mod.CLASS_NAMES[pred[i]],base_plus_local_pred=mod.CLASS_NAMES[lp[i]],base_plus_global_pred=mod.CLASS_NAMES[gp[i]],full_competitor=mod.CLASS_NAMES[competitor[i]],baseline_true_margin=float(bm[i]),full_true_margin=float(fm[i]),local_only_true_margin=float(lm[i]),global_only_true_margin=float(gm[i]),global_true_minus_fullcompetitor=float(dg[i]),local_true_minus_fullcompetitor=float(dl[i]),canceled_correction=bool(canceled[i]),local_fix=bool(localfix[i]),local_new_error=bool(harmed[i]),numeric_margin_bound=float(bound[i]))
    for name,z in [('base',base),('full',full),('local_only',local),('global_only',globalonly),('global_contribution',g),('local_contribution',l)]:
     for c,cn in enumerate(mod.CLASS_NAMES):r[name+'_'+cn]=float(z[i,c])
    records.append(r)
 # Fixed gate requires an actual lost correction, not merely opposite-sign increments.
 cc=dec['CROSS'];sh=dec['SHUFFLED_CROSS'];ccorrect=int((cc['lp'][hold]==y[hold]).sum());shcorrect=int((sh['lp'][hold]==y[hold]).sum());bcorrect=int((bp[hold]==y[hold]).sum())
 unique=cc['canceled']&(sh['lp']!=y)
 checks=dict(at_least_one_robust_canceled_correction=bool(cc['canceled'][hold].any()),at_least_one_canceled_correction_not_in_shuffle=bool(unique[hold].any()),local_only_net_gain_and_better_than_shuffle=bool(ccorrect>bcorrect and ccorrect>shcorrect))
 gate=dict(allowed=all(checks.values()),checks=checks,internal_counts=dict(baseline=bcorrect,cross_local_only=ccorrect,shuffled_local_only=shcorrect,cross_canceled=int(cc['canceled'][hold].sum()),cross_specific_canceled=int(unique[hold].sum())),action='ONE_FIXED_LOCAL_ONLY_ADAPTATION_ALLOWED' if all(checks.values()) else 'STOP_NO_TRAINING',opposite_signs_are_not_sufficient=True)
 table('per_record_contribution.csv',records);table('contribution_summary.csv',summary);table('counterfactual_metrics.csv',metricrows);table('per_class_counterfactual_metrics.csv',classrows);save('counterfactual_full_metrics.json',allmetrics);save('conditional_training_gate.json',gate)
 special=[r for r in records if r['split']=='internal122' and (r['canceled_correction'] or r['local_fix'] or r['local_new_error'] or r['baseline_pred']!=r['full_pred'])]
 if special:table('internal_error_casebook.csv',special)
 with (H/'contribution_arrays.npz').open('xb') as f:np.savez_compressed(f,**components)
 assert all(sha(Path(n))==w for n,w in READ.items())
 save('analysis_completed.json',dict(state='completed',gate=gate,inputs=READ,records=610,all_native_outputs_bitwise=True,model_forward_calls=0,backward_calls=0,optimizer_instances=0,parameter_updates=0,GPU_used=False,Test=False,new79_access=False,elapsed_seconds=time.monotonic()-START,unix=time.time()))
 print(json.dumps(dict(gate=gate,summaries=[s for s in summary if s['split']=='internal122']),ensure_ascii=False))
if __name__=='__main__':
 try:main()
 except Exception as e:save('analysis_failed.json',dict(error=str(e),traceback=traceback.format_exc(),action='STOP_NO_RETRY'));raise
