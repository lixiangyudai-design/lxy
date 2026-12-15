"""Fixed 11-label adaptation. Fit on train, threshold on validation, seal before test scoring."""
from pathlib import Path
import torch, json, hashlib, csv
import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score

H=Path(__file__).resolve().parent
def read(name):return json.loads((H/name).read_text(encoding='utf-8-sig'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def out(name,d):
 with (H/name).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,allow_nan=False)
def tt(a):return torch.as_tensor(a,dtype=torch.float32)
def sigmoid(z):return expit(z.astype(np.float64))
def fit_affine(x,y,weight,steps=160,lr=.02):
 x=tt(x);y=tt(y);w=tt(weight);w=w/w.sum()
 center=(w[:,None]*x).sum(0);scale=((w[:,None]*(x-center).square()).sum(0).sqrt()).clamp_min(1e-5)
 x=(x-center)/scale;L=x.shape[1]
 A=torch.zeros((L,y.shape[1]),requires_grad=True);b=torch.zeros(y.shape[1],requires_grad=True)
 opt=torch.optim.Adam([A,b],lr=lr)
 for _ in range(steps):
  opt.zero_grad(set_to_none=True)
  loss=(torch.nn.functional.binary_cross_entropy_with_logits(x@A+b,y,reduction='none').mean(1)*w).sum()+.001*A.square().sum()/y.shape[1]
  assert torch.isfinite(loss)
  loss.backward();opt.step()
 return dict(center=center.numpy(),scale=scale.numpy(),A=A.detach().numpy(),b=b.detach().numpy())
def predict(m,x):return ((x-m['center'])/m['scale'])@m['A']+m['b']
def bags(indices,owners,offsets):
 return np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in indices])
def stack(z,cfp,octv,mode,ii):
 J=len(ii);r=z['route' if mode else 'single_route'][ii].astype(np.float32)
 assert np.isfinite(r).all() and np.all(r>=0) and np.allclose(r.sum(1),1,atol=2e-6)
 r=np.maximum(r,1e-7);r=r/r.sum(1,keepdims=True)
 f=predict(cfp,z['CFP_CLS'][ii])
 o=np.empty_like(f);ctx=np.empty((J,1536),dtype=np.float32)
 ctx[:,:768]=z['CFP_CLS'][ii]; off=z['offsets']
 for j,i in enumerate(ii):
  v=z['OCT_per_view_CLS'][off[i]:off[i+1]]
  if mode and len(v)>1:
   m=z['OCT_mean_CLS'][i];ls=predict(octv,v)
   pred=predict(octv,m[None])[0]
   assert np.max(np.abs(pred-ls.mean(0))) < 1e-4
   e=ls.astype(np.float64);e-=e.mean(1,keepdims=True)
   o[j]=pred+np.median(e,axis=0)-e.mean(0)
  else:
   m=z['OCT_first_CLS'][i];o[j]=predict(octv,m[None])[0]
  ctx[j,768:]=m
 return f,o,r,ctx
def merge(v,delta=0):
 f,o,r,ctx=v
 g=(np.log(r[:,0])-np.log(r[:,1])).astype(np.float64)
 p=expit(g+delta)
 return (p[:,None]*f+(1-p[:,None])*o).astype(np.float32),p
def bce(z,y):return (np.logaddexp(0,z)-y*z).mean(axis=1)
def std(x):return x.mean(0),x.std(0).clip(1e-5)
def scaled(x,c,s):return ((x-c)/s).astype(np.float32)
def route_fit(x,base,y,previous=0):
 # Original-style zero-initialized scalar log-ratio residual; optimize multi-label BCE.
 x=tt(x);f,o,r,_=base; f,o,r,y,previous=map(tt,(f,o,r,y,previous))
 g=r[:,0].log()-r[:,1].log()+previous
 A=torch.zeros(x.shape[1],requires_grad=True);b=torch.zeros((),requires_grad=True)
 opt=torch.optim.Adam([A,b],lr=.01)
 for j in range(200):
  opt.zero_grad(set_to_none=True)
  rho=(g+x@A+b).sigmoid()[:,None];logits=rho*f+(1-rho)*o
  loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)+.001*A.square().sum()
  assert torch.isfinite(loss);loss.backward();opt.step()
 return dict(A=A.detach().numpy(),b=float(b.detach()))
def guard(base,y,delta,previous=0):
 b0=bce(merge(base,previous)[0],y)
 for alpha in (1.,.5,.25,.125,.0625,.03125,0.):
  if (bce(merge(base,previous+alpha*delta)[0],y)<=b0+1e-7).all():return alpha
 raise AssertionError('zero residual must preserve anchor')
def context_f(v):
 f,o,r,_=v
 return np.column_stack((f,o,r)).astype(np.float32)
def mdlroute(oof,y,rsel):
 fit=~rsel; a=tuple(q[fit] for q in oof)
 x=context_f(oof);mu,sig=std(x[fit]); x=scaled(x,mu,sig)
 rng=np.random.default_rng(0)
 fixed=rng.standard_normal((24,8)).astype(np.float32)/np.sqrt(24)
 h=lambda t:(.5*t*(1+np.tanh(.79788456*(t+.044715*t**3)))).astype(np.float32)
 feat=h(x@fixed)
 anchor=route_fit(feat[fit],a,y[fit])
 raw=feat@anchor['A']+anchor['b']
 safe=guard(a,y[fit],raw[fit])
 cls=oof[3];pm,ps=std(cls[fit]);u=scaled(cls,pm,ps)
 Q=rng.standard_normal((1536,8)).astype(np.float32)/np.sqrt(1536)
 V=rng.standard_normal((24,8)).astype(np.float32)/np.sqrt(24)
 a1=x@V;a2=u@Q;v=a1+a2
 cm,cs=std(v[fit]);v=scaled(v,cm,cs)
 candidate=route_fit(v[fit],a,y[fit],safe*raw[fit])
 d=v@candidate['A']+candidate['b']
 za,ga=merge(oof,safe*raw);zb,gb=merge(oof,safe*raw+d)
 selector_view=lambda za,zb,ga,gb:np.column_stack((sigmoid(za),sigmoid(zb),ga,gb)).astype(np.float32)
 feat_sel=selector_view(za,zb,ga,gb)
 # Only train-group out-of-fold classifier predictions; candidate is not fitted on rsel patients.
 ybin=(bce(zb,y)+1e-7<bce(za,y)).astype(np.float32)
 # If there is no positive preference, keep all. Otherwise train fixed logistic gate.
 model=None
 if ybin[rsel].any():
  model=fit_affine(feat_sel[rsel],ybin[rsel,None],np.ones(rsel.sum()),steps=200,lr=.001)
 def apply(v0):
  x=scaled(context_f(v0),mu,sig)
  v=scaled(x@V+scaled(v0[3],pm,ps)@Q,cm,cs)
  aa=safe*(h(x@fixed)@anchor['A']+anchor['b'])
  cc=v@candidate['A']+candidate['b']
  a,b=merge(v0,aa); c,d=merge(v0,aa+cc)
  take=np.zeros(len(a),dtype=bool) if model is None else predict(model,selector_view(a,c,b,d))[:,0]>0
  return np.where(take[:,None],c,a),take
 states=dict(anchor_A=anchor['A'],anchor_b=anchor['b'],anchor_scale=safe,candidate_A=candidate['A'],
    candidate_b=candidate['b'],anchor_hidden=fixed,score_center=mu,score_scale=sig,cls_center=pm,cls_scale=ps,
    cls_projection=Q,score_projection=V,candidate_center=cm,candidate_scale=cs)
 if model is not None:states.update({f"selector_{k}":v for k,v in model.items()})
 return apply, states, dict(anchor_safe_scale=safe,selector_training_rows=int(rsel.sum()),
   selector_adopt_preferences=int(ybin[rsel].sum()),selector_active=model is not None)
def save_csv(name,rows):
 with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fit_thresholds(prob,y):
 grid=np.arange(1,20)*.05
 def f1(p,y):
  true=p&y;den=p.sum()+y.sum()
  return 2*true.sum()/den if den else 0.
 return np.array([max(grid,key=lambda t:(f1(prob[:,c]>=t,y[:,c]),-abs(round(t,2)-.5),-t)) for c in range(y.shape[1])])
def metric(p,t,y,labels):
 pred=p>=t; a=pred&y; b=pred&~y; c=~pred&y; d=~pred&~y
 C=y.shape[1]
 def d0(n,d):return float(n/d) if d else 0.
 per=[]
 for i,n in enumerate(labels):
  tp,fp,fn,tn=map(int,(a[:,i].sum(),b[:,i].sum(),c[:,i].sum(),d[:,i].sum()))
  rr=d0(tp,tp+fn);sp=d0(tn,tn+fp);prec=d0(tp,tp+fp)
  assert 0<y[:,i].sum()<len(y),n
  per.append(dict(label=n,positives=tp+fn,TP=tp,FP=fp,FN=fn,TN=tn,Recall=rr,Specificity=sp,Precision=prec,
   F1=d0(2*tp,2*tp+fp+fn),S2=d0(2*rr*sp,rr+sp),AP=float(average_precision_score(y[:,i],p[:,i])),
   AUC=float(roc_auc_score(y[:,i],p[:,i])),threshold=float(t[i])))
 A,B,D=map(int,(a.sum(),b.sum(),c.sum()))
 summary=dict(N=len(y),exact=int((pred==y).all(1).sum()),ExactAccuracy=float((pred==y).all(1).mean()),
  HammingLoss=float((pred!=y).mean()),MacroPrecision=np.mean([x['Precision'] for x in per]),
  MacroRecall=np.mean([x['Recall'] for x in per]),MacroF1=np.mean([x['F1'] for x in per]),
  mAP=np.mean([x['AP'] for x in per]),mAUC=np.mean([x['AUC'] for x in per]),mS2=np.mean([x['S2'] for x in per]),
  MacroSpecificity=np.mean([x['Specificity'] for x in per]),MicroF1=d0(2*A,2*A+B+D))
 return summary,per,pred

def fit():
 code_lock=read('code_lock.json');assert all(sha(H/n)==d for n,d in code_lock.items())
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 split=read('split_receipt.json');assert sha(H/'cohort.json')==split['cohort_sha256'];c=read('cohort.json')
 src=read('delivery.json')
 for name,h in src.items():assert sha(H/name)==h,name
 meta=read('frozen_upstream/completed.json');assert meta['all_frozen'] and not meta['old_EI_Test_opened'] and meta['training_updates']==0
 roles=np.array([r['role'] for r in c]);patients=np.array([r['patient'] for r in c]);idx=np.arange(len(c))
 train=idx[roles=='train'];dev=idx[roles=='validation'];test=idx[roles=='test'];n=len(train)
 assert (n,len(dev),len(test))==(557,119,122)
 # Bind only training and validation targets; no readout selection uses test outcomes.
 yt=np.array([c[i]['y'] for i in train],dtype=np.float32)
 yd=np.array([c[i]['y'] for i in dev],dtype=bool)
 folds=list(GroupKFold(5,shuffle=True,random_state=0).split(train,groups=patients[train]))
 rsel=np.zeros(n,dtype=bool);rsel[folds[-1][1]]=True
 predicted={};cuts={};metaM={};params={}
 for bit,tag in enumerate(['MSRA_OFF','MSRA_ON']):
  with np.load(H/f'frozen_upstream/{tag}.npz',allow_pickle=False) as file:z={k:file[k] for k in file.files}
  ids=[r['cfp']+','+' '.join(r['oct']) for r in c]
  assert z['ids'].tolist()==ids and np.array_equal(np.diff(z['offsets']),[len(r['oct']) for r in c])
  off=z['offsets'];K=np.diff(off);owners=np.repeat(idx,K)
  def heads(loc):
   use=train[loc];views=bags(use,owners,off)
   f=fit_affine(z['CFP_CLS'][use],yt[loc],np.ones(len(use)))
   full=np.zeros((len(c),len(split['labels'])),dtype=np.float32);full[use]=yt[loc]
   o=fit_affine(z['OCT_per_view_CLS'][views],full[owners[views]],1./K[owners[views]])
   return f,o
  first,second=([],[])
  for fitid,held in folds:
   assert not set(patients[train[fitid]])&set(patients[train[held]])
   f,o=heads(fitid)
   for b,M in enumerate((first,second)):M.append((held,stack(z,f,o,b,train[held])))
  finalf,finalo=heads(np.arange(n))
  for label,head in [('cfp',finalf),('oct',finalo)]:
   params.update({f'M{bit}_{label}_{k}':v for k,v in head.items()})
  for b,M in enumerate((first,second)):
   order=np.argsort(np.concatenate([q[0] for q in M]))
   oof=tuple(np.concatenate([v[j] for _,v in M])[order] for j in range(4))
   assert sorted(np.concatenate([q[0] for q in M]).tolist())==list(range(n))
   infer,states,m=mdlroute(oof,yt,rsel)
   params.update({f'M{bit}{b}_route_{k}':v for k,v in states.items()})
   vd=stack(z,finalf,finalo,b,dev);vt=stack(z,finalf,finalo,b,test)
   for j in (0,1):
    arm=f'M{bit}{b}{j}'
    if j:
     dp,_=infer(vd);tp,adopt=infer(vt);metaM[arm]=dict(**m,test_adopted_without_labels=int(adopt.sum()))
    else:dp,_=merge(vd);tp,_=merge(vt)
    cuts[arm]=fit_thresholds(sigmoid(dp),yd).tolist()
    predicted[arm]=tp
    print('sealed arm',arm,flush=True)
  # Toggling module 2 is mathematically identity for single-OCT frozen readout, before validation thresholds.
  ms=K[test]==1
  assert np.max(np.abs(predicted[f'M{bit}00'][ms]-predicted[f'M{bit}10'][ms]))<2e-6
 with (H/'sealed_test_logits.npz').open('xb') as f:np.savez_compressed(f,indices=test,**predicted)
 with (H/'fitted_heads.npz').open('xb') as f:np.savez_compressed(f,**params)
 out('adaptation_lock.json',dict(architecture='frozen EI plus re-fitted 11-label heads and adapted route',fit_labels='train only',validation_only='threshold selection',
  test_labels_used_during_fit=False,group_folds=5,train_count=n,labels=split['labels'],thresholds=cuts,
  mod3=metaM,params_sha256=sha(H/'fitted_heads.npz'),logits_sha256=sha(H/'sealed_test_logits.npz')))
def evaluate():
 c=read('cohort.json');m=read('adaptation_lock.json')
 assert m['params_sha256']==sha(H/'fitted_heads.npz')
 assert not m['test_labels_used_during_fit'] and m['logits_sha256']==sha(H/'sealed_test_logits.npz')
 C=m['labels']; scores=[];per=[];choices={};predrows=[]
 with np.load(H/'sealed_test_logits.npz',allow_pickle=False) as f:
  ids=f['indices'];assert len(ids)==122 and all(c[i]['role']=='test' for i in ids)
  y=np.array([c[i]['y'] for i in ids],dtype=bool)
  for arm in sorted(m['thresholds']):
   pr=sigmoid(f[arm]);t=np.array(m['thresholds'][arm])
   agg,cls,p=metric(pr,t,y,C);choices[arm]=p
   scores.append(dict(arm=arm,**agg));per.extend(dict(arm=arm,**k) for k in cls)
   predrows.extend(dict(arm=arm,exam=c[i]['id'],true_labels=';'.join(np.array(C)[y[j]]),
                         predicted_labels=';'.join(np.array(C)[p[j]]),probs=json.dumps(pr[j].tolist())) for j,i in enumerate(ids))
 pair=[]
 for arm,p in sorted(choices.items()):
  for bit in range(1,4):
   if arm[bit]=='1':continue
   new=arm[:bit]+'1'+arm[bit+1:];q=choices[new]
   q1=(q==y);p1=(p==y);a=p1.all(1);b=q1.all(1)
   pair.append(dict(module=f'M{bit}',before=arm,after=new,exam_corrected=int((~a&b).sum()),
                    exam_new_errors=int((a&~b).sum()),label_corrected=int((~p1&q1).sum()),
                    label_new_errors=int((p1&~q1).sum())))
 save_csv('test_all_8_metrics.csv',scores);save_csv('test_all_11_labels.csv',per)
 save_csv('test_module_edges.csv',pair);save_csv('test_predictions.csv',predrows)
 print(json.dumps(scores,indent=2))
if __name__=='__main__':
 import sys
 {'fit':fit,'evaluate':evaluate}[sys.argv[1]]()