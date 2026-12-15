"""One bounded CPU reliability probe; DEV79 used for initialization only."""
from pathlib import Path
import csv,hashlib,json,time,traceback,os
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from reliability import TCPPair,modulate_route,fuse
H=Path(__file__).resolve().parent;START=time.monotonic();STAGE='source';READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def robust(z):
 output=[]
 for i in range(len(z['ids'])):
  bag=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(np.float64);e=bag-bag.mean(1,keepdims=True);adj=np.median(e,axis=0)-e.mean(0)
  output.append(z['OCT_mean_logits'][i].astype(np.float32)+adj.astype(np.float32))
 return np.stack(output)
def statehash(model):
 h=hashlib.sha256()
 for n,p in model.state_dict().items():h.update(n.encode());h.update(p.detach().numpy().tobytes())
 return h.hexdigest()
def make_data(ft,z):
 assert all(np.array_equal(ft[k],z[k]) for k in ['ids','labels']) and np.array_equal(ft['candidate_counts'],z['counts'])
 scores=torch.from_numpy(np.stack([z['CFP_logits'].astype(np.float32),robust(z)],1));route=torch.from_numpy(z['route'])
 assert not scores.requires_grad and not route.requires_grad
 original=fuse(scores,route);assert np.array_equal(original.numpy(),z['baseline_logits'])
 return torch.from_numpy(ft['cfp']),torch.from_numpy(ft['oct_mean']),scores,route,original
def summaries(pred,target,scores,y,fitidx,indices):
 pr=pred[indices];tt=target[indices];correct=scores.argmax(2).numpy()==y[:,None];constant=target[fitidx].mean(0);pm=F.softmax(scores.double(),dim=2).amax(2).numpy()
 data=[]
 for j,name in enumerate(['CFP','OCT_ROBUST']):
  yy=correct[indices,j];data.append(dict(branch=name,N=len(indices),TCP_MSE=float(np.mean((pr[:,j]-tt[:,j])**2)),constant_MSE=float(np.mean((constant[j]-tt[:,j])**2)),max_softmax_MSE=float(np.mean((pm[indices,j]-tt[:,j])**2)),TCP_MAE=float(np.mean(np.abs(pr[:,j]-tt[:,j]))),correctness_AUROC=None if len(set(yy))<2 else float(roc_auc_score(yy,pr[:,j])),wrong_count=int((~yy).sum())))
 mask=correct[indices,0]!=correct[indices,1];idx=indices[mask];picks=(pred[idx,0]<=pred[idx,1]).astype(int);mpicks=(pm[idx,0]<=pm[idx,1]).astype(int)
 selection=dict(N_exactly_one_correct=len(idx),TCP_selection_correct=int(correct[idx,picks].sum()),always_OCT_correct=int(correct[idx,1].sum()),max_softmax_selection_correct=int(correct[idx,mpicks].sum()),ties_choose='OCT',scope='Relative-selection description, not new four-class fused model evaluation')
 return data,selection
def main():
 global STAGE
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='one CPU reliability-head fit only'))
 protocol=read(H/'protocol.json');split=read(H/'split_locked.json');expected=read(H/'input_manifest.json');payload=read(H/'payload_SHA256.json')
 assert all(sha(p)==v for p,v in expected.items()) and all(sha(H/p)==v for p,v in payload.items())
 for p,h in expected.items():READS[p]=h
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 tr=arr(protocol['paths']['train_features']);tb=arr(protocol['paths']['train_baseline']);va=arr(protocol['paths']['val_features']);vb=arr(protocol['paths']['val_baseline'])
 provenance=read(protocol['paths']['feature_provenance']);assert provenance['model_state_sha256']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
 assert len(tr['ids'])==610 and len(va['ids'])==79 and not set(tr['ids'])&set(va['ids'])
 cf,oc,scores,route,base=make_data(tr,tb);vf,vo,vs,vr,vbase=make_data(va,vb);model=TCPPair().cpu();assert sum(p.numel() for p in model.parameters())==1538
 assert all(p.device.type=='cpu' for p in model.parameters());initial_state=statehash(model)
 STAGE='zero_update_initialization_and_gradient_probe';identity={}
 for name,ff,oo,ss,rr,bb,counts in [('train610',cf,oc,scores,route,base,tb['counts']),('dev79',vf,vo,vs,vr,vbase,vb['counts'])]:
  with torch.no_grad():r=model(ff,oo);newroute=modulate_route(rr,r);zz=fuse(ss,newroute)
  assert torch.equal(r,torch.full_like(r,.5)) and torch.equal(newroute,rr) and torch.equal(zz,bb)
  identity[name]=dict(N=len(bb),max_logits_difference=float((zz-bb).abs().max()),max_probability_difference=float((F.softmax(zz,1)-F.softmax(bb,1)).abs().max()),logits_bitwise_equal=True,route_bitwise_equal=True,predictions_identical=True,single_records=int((counts==1).sum()),multi_records=int((counts>1).sum()),single_identity=True,multi_identity=True)
 fitidx=np.asarray(split['fit_indices']);holdidx=np.asarray(split['holdout_indices']);assert len(fitidx)==488 and len(holdidx)==122 and not set(fitidx)&set(holdidx)
 assert tr['ids'][fitidx].tolist()==split['fit_ids'] and tr['ids'][holdidx].tolist()==split['holdout_ids']
 yi=torch.from_numpy(tb['labels']);target_tensor=F.softmax(scores.double(),dim=2).gather(2,yi[:,None,None].expand(-1,2,1)).squeeze(2).float().detach();target=target_tensor.numpy()
 gradients=[];params=list(model.parameters());pr=model(cf[fitidx],oc[fitidx]);mse=F.mse_loss(pr,target_tensor[fitidx]);gr=torch.autograd.grad(mse,params)
 for (name,param),grad in zip(model.named_parameters(),gr):
  assert grad is not None and torch.isfinite(grad).all() and grad.norm()>0;gradients.append(dict(objective='TCP_MSE',parameter=name,norm=float(grad.norm()),finite=True,nonzero=True))
 logits=fuse(scores[fitidx],modulate_route(route[fitidx],model(cf[fitidx],oc[fitidx])));ce=F.cross_entropy(logits,yi[fitidx]);gr=torch.autograd.grad(ce,params)
 for (name,param),grad in zip(model.named_parameters(),gr):
  assert grad is not None and torch.isfinite(grad).all() and grad.norm()>0;gradients.append(dict(objective='cached_fusion_CE_DIAGNOSTIC_ONLY',parameter=name,norm=float(grad.norm()),finite=True,nonzero=True))
 assert all(p.grad is None for p in params) and statehash(model)==initial_state
 save('initialization_equivalence.json',identity);table('零更新梯度核验.csv',gradients)
 save('precheck_passed_before_fit.json',dict(initial_model_sha256=initial_state,all_init_checks_passed=True,no_precheck_updates=True,parameter_count=1538,original_model_loaded=False,original_model_forward=0,frozen_cached_tensors_require_grad=False,fit_not_started=True,unix=time.time()))
 # DEV79 is never evaluated by the trained head; only the fitting split updates it.
 del vf,vo,vs,vr,vbase,va,vb
 STAGE='single_CPU_fit_200_updates';opt=torch.optim.Adam(params,lr=.001,weight_decay=0.);history=[]
 for step in range(1,201):
  opt.zero_grad(set_to_none=True);pred=model(cf[fitidx],oc[fitidx]);loss=F.mse_loss(pred,target_tensor[fitidx]);assert torch.isfinite(loss);loss.backward()
  norm=float(torch.sqrt(sum(p.grad.square().sum() for p in params)));assert np.isfinite(norm) and norm>0
  opt.step();history.append(dict(step=step,TCP_training_MSE=float(loss.detach()),gradient_norm=norm))
 opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params)
 with torch.no_grad():pred=model(cf,oc).numpy()
 train_summary,train_selection=summaries(pred,target,scores,tb['labels'],fitidx,fitidx);hold_summary,hold_selection=summaries(pred,target,scores,tb['labels'],fitidx,holdidx)
 targetpass=all(x['TCP_MSE']<x['constant_MSE'] for x in hold_summary);selectionpass=hold_selection['N_exactly_one_correct']>0 and hold_selection['TCP_selection_correct']>hold_selection['always_OCT_correct'] and hold_selection['TCP_selection_correct']>hold_selection['max_softmax_selection_correct']
 checkpoint=H/'reliability_endpoint0200.pt';assert not checkpoint.exists();torch.save(dict(state_dict=model.state_dict(),protocol_sha256=sha(H/'protocol.json'),split_sha256=sha(H/'split_locked.json'),steps=200,parameters=1538,scope='Reliability probe, not qualified final fused model'),checkpoint)
 with (H/'reliability_predictions.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tb['labels'],fit_indices=fitidx,holdout_indices=holdidx,target_TCP=target,predicted_TCP=pred,branch_scores=scores.numpy())
 table('训练损失.csv',history);table('可靠性读出对照.csv',[dict(split=name,**r) for name,records in [('fit488',train_summary),('internal_holdout122',hold_summary)] for r in records])
 classrows=[]
 correct=scores.argmax(2).numpy()==tb['labels'][:,None]
 for name,idx in [('fit488',fitidx),('internal_holdout122',holdidx)]:
  for c,cls in enumerate(protocol['class_order']):
   ix=idx[tb['labels'][idx]==c]
   for j,branch in enumerate(['CFP','OCT_ROBUST']):classrows.append(dict(split=name,class_name=cls,branch=branch,N=len(ix),wrong_count=int((~correct[ix,j]).sum()),TCP_MSE=float(np.mean((pred[ix,j]-target[ix,j])**2)),target_TCP_min=float(target[ix,j].min()),target_TCP_max=float(target[ix,j].max()),correctness_AUROC=None if len(set(correct[ix,j]))<2 else float(roc_auc_score(correct[ix,j],pred[ix,j]))))
 table('逐类监督覆盖与误差.csv',classrows)
 assert all(sha(p)==h for p,h in READS.items()) and not torch.cuda.is_initialized()
 save('completed.json',dict(state='completed',updates=200,real_fit_runs=1,parameters=1538,init_pass=True,gradient_pass=True,target_learnability_pass=targetpass,relative_usefulness_pass=selectionpass,train_summary=train_summary,holdout_summary=hold_summary,train_selection=train_selection,holdout_selection=hold_selection,checkpoint_sha256=sha(checkpoint),elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),input_hashes_unchanged=True,original_model_updates=0,original_model_forward=0,trained_head_DEV79_evaluations=0,Test=False,GPU=False,next='STOP_NO_CLASSIFICATION_TRAINING_OR_SEARCH'))
 print(json.dumps(dict(state='completed',init_pass=True,target_learnability_pass=targetpass,relative_usefulness_pass=selectionpass,holdout_summary=hold_summary,holdout_selection=hold_selection,seconds=time.monotonic()-START)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),stop='NO_AUTO_RETRY'));raise
