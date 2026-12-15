"""One fixed loss control: pairwise logistic ranking on TRAIN preferences."""
from pathlib import Path
import csv,hashlib,json,time,traceback,os
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from model import ClassAwareCalibration,modulate,fuse
H=Path(__file__).resolve().parent;START=time.monotonic();STAGE='source';READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def branches(z):
 m=[]
 for i in range(len(z['ids'])):
  b=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(float);e=b-b.mean(1,keepdims=True);m.append(z['OCT_mean_logits'][i]+(np.median(e,axis=0)-e.mean(0)).astype(np.float32))
 return np.stack([z['CFP_logits'],np.stack(m)],1)
def describe(s):
 p=torch.softmax(s.double(),dim=2);v=p.sort(2,descending=True).values;d=torch.stack([v[:,:,0],v[:,:,0]-v[:,:,1],-(p*p.log()).sum(2)/np.log(4)],2).float()
 return torch.cat([d,p.float()],2),v[:,:,0].float()
def rank_loss(q,b):
 mask=b[:,0]!=b[:,1];assert mask.any();t=b[mask,0]-b[mask,1]
 score=torch.log(q)-torch.log1p(-q)
 return F.softplus(-t*(score[mask,0]-score[mask,1])).mean()
def main():
 global STAGE
 p=js(H/'protocol.json');split=js(H/'split_locked.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json')
 assert all(sha(x)==v for x,v in manifest.items()) and all(sha(H/x)==v for x,v in payload.items())
 for x,v in manifest.items():READS[x]=v
 assert sha(H/'model.py')==sha(p['paths']['previous_model'])
 save('started.json',dict(pid=os.getpid(),unix=time.time(),configuration_fixed=True))
 torch.manual_seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 a=ar(p['paths']['previous_predictions']);tr=ar(p['paths']['train_baseline']);va=ar(p['paths']['val_baseline']);fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 assert np.array_equal(a['ids'],tr['ids']) and np.array_equal(a['labels'],tr['labels']) and not set(tr['ids'])&set(va['ids'])
 target=torch.from_numpy(a['target_correctness']);features=torch.from_numpy(a['features_ORDERED_CLASS']);maximum=torch.from_numpy(a['maximum_Softmax']);scores=torch.from_numpy(branches(tr));route=torch.from_numpy(tr['route'])
 assert np.array_equal(scores.numpy(),a['branch_scores']) and np.array_equal((scores.argmax(2)==torch.from_numpy(tr['labels'])[:,None]).float().numpy(),a['target_correctness'])
 derived,mx=describe(scores);assert torch.equal(derived,features) and torch.equal(mx,maximum)
 model=ClassAwareCalibration().cpu();assert sum(x.numel() for x in model.parameters())==16
 identity={}
 for name,z,ff,mm in [('train610',tr,features,maximum),('dev79',va,*describe(torch.from_numpy(branches(va))))]:
  ss=torch.from_numpy(branches(z));rr=torch.from_numpy(z['route']);bb=torch.from_numpy(z['baseline_logits'])
  with torch.no_grad():q=model(ff,mm);gg=modulate(rr,q,mm);zz=fuse(ss,gg)
  assert torch.equal(q,mm) and torch.equal(gg,rr) and torch.equal(zz,bb);identity[name]=dict(N=len(bb),logits_bitwise_equal=True,max_logits_difference=0.)
 save('initialization.json',identity);del va
 mask=(target[fit,0]!=target[fit,1]);assert int(mask.sum())==81
 save('effective_training_pairs.json',dict(fit_records=488,preferences=81,CFP_preferred=int((target[fit][mask,0]==1).sum()),OCT_preferred=int((target[fit][mask,1]==1).sum()),both_same_correctness_not_supervised=407 if False else int((~mask).sum()),labels_used_only_to_define_TRAIN_loss=True))
 STAGE='one_CPU_ranking_fit';opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);history=[];gradients=[]
 for step in range(1,201):
  opt.zero_grad(set_to_none=True);q=model(features[fit],maximum[fit]);loss=rank_loss(q,target[fit]);assert torch.isfinite(loss);loss.backward()
  for name,x in model.named_parameters():
   assert x.grad is not None and torch.isfinite(x.grad).all()
   if step==1:assert x.grad.norm()>0;gradients.append(dict(parameter=name,norm=float(x.grad.norm())))
  norm=float(torch.sqrt(sum(x.grad.square().sum() for x in model.parameters())));opt.step();history.append(dict(step=step,ranking_loss=float(loss.detach()),gradient_norm=norm))
 opt.zero_grad(set_to_none=True)
 with torch.no_grad():prediction=model(features,maximum).numpy()
 refs=dict(MAX_SOFTMAX=maximum.numpy(),PREVIOUS_16_MSE=a['pred_ORDERED_CLASS'],SORTED_16_MSE=a['pred_SORTED_CONTROL'],RELATIVE_RANK=prediction);tn=target.numpy();metrics=[];selection={};details=[]
 for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
  pairs=ix[tn[ix,0]!=tn[ix,1]];selection[splitname]={}
  for name,values in refs.items():
   for j,branch in enumerate(['CFP','OCT_ROBUST']):metrics.append(dict(split=splitname,model=name,branch=branch,N=len(ix),binary_Brier=float(np.mean((values[ix,j]-tn[ix,j])**2)),correctness_AUROC=float(roc_auc_score(tn[ix,j],values[ix,j]))))
   choice=(values[pairs,0]<=values[pairs,1]).astype(int);bc=(maximum.numpy()[pairs,0]<=maximum.numpy()[pairs,1]).astype(int);good=tn[pairs,choice].astype(bool);bg=tn[pairs,bc].astype(bool)
   selection[splitname][name]=dict(N=len(pairs),correct=int(good.sum()),improves_vs_maximum=int((good&~bg).sum()),harms_vs_maximum=int((~good&bg).sum()))
  if splitname=='internal_development122':
   for i in ix:
    row=dict(id=str(tr['ids'][i]),true_class=p['class_order'][tr['labels'][i]],CFP_correct=int(tn[i,0]),OCT_correct=int(tn[i,1]),exactly_one_correct=bool(tn[i,0]!=tn[i,1]))
    for name,values in refs.items():row[name+'_CFP']=float(values[i,0]);row[name+'_OCT']=float(values[i,1]);ch=0 if values[i,0]>values[i,1] else 1;row[name+'_selected_branch']=['CFP','OCT'][ch];row[name+'_selection_correct']=bool(tn[i,ch])
    details.append(row)
 sel=selection['internal_development122'];assert sel['MAX_SOFTMAX']['correct']==18 and sel['PREVIOUS_16_MSE']['correct']==18
 decision_pass=sel['RELATIVE_RANK']['correct']>max(sel[n]['correct'] for n in ['MAX_SOFTMAX','PREVIOUS_16_MSE','SORTED_16_MSE'])
 brier_pass=all(next(r['binary_Brier'] for r in metrics if r['split']=='internal_development122' and r['model']=='RELATIVE_RANK' and r['branch']==b)<next(r['binary_Brier'] for r in metrics if r['split']=='internal_development122' and r['model']=='MAX_SOFTMAX' and r['branch']==b) for b in ['CFP','OCT_ROBUST'])
 ck=H/'ranking_endpoint0200.pt';assert not ck.exists();torch.save(dict(state_dict=model.state_dict(),steps=200,parameters=16,protocol_sha256=sha(H/'protocol.json'),loss=p['loss']),ck)
 with (H/'predictions_TRAIN_source_only.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tr['labels'],fit_indices=fit,holdout_indices=hold,features=features.numpy(),maximum_Softmax=maximum.numpy(),target_correctness=tn,branch_scores=scores.numpy(),ranking_q=prediction,previous_16_MSE=a['pred_ORDERED_CLASS'],sorted_16_MSE=a['pred_SORTED_CONTROL'])
 table('training_loss.csv',history);table('metrics_comparison.csv',metrics);table('internal122_predictions.csv',details);table('initial_gradient.csv',gradients)
 assert all(sha(x)==h for x,h in READS.items()) and not torch.cuda.is_initialized()
 save('completed.json',dict(state='completed',parameters=16,fit_runs=1,updates=200,effective_fit_preferences=81,identity=identity,selection=selection,metrics=metrics,selection_pass=decision_pass,Brier_protection_pass=brier_pass,qualified=decision_pass and brier_pass,checkpoint_sha256=sha(ck),elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),source_hashes_unchanged=True,original_model_forward=0,original_model_updates=0,trained_DEV79_calls=0,GPU=False,Test=False,next='STOP_NO_EXTRA_UPDATES_OR_DEV79_ENDPOINT'))
 print(json.dumps(dict(state='completed',selection=sel,selection_pass=decision_pass,Brier_protection_pass=brier_pass,metrics=[r for r in metrics if r['split']=='internal_development122'],seconds=time.monotonic()-START)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_AUTO_RETRY'));raise
